# Transfer learning em domínio distante: ResNet-18 no EuroSAT

Projeto final de Machine Learning, Insper, 2026/2.

## 1. Contexto

Quase todo projeto de visão computacional começa de uma rede pré-treinada em
ImageNet. O ImageNet é um conjunto de fotografias de objetos, animais e cenas do
dia a dia, quase sempre tiradas de frente e com o objeto no centro. Imagem de
satélite é outra coisa. A câmera olha de cima, não existe um objeto principal, e
o que separa uma classe da outra é textura e padrão espacial, não forma.

Isso dá para ver direto no modelo. No notebook de exploração passamos imagens
do EuroSAT pela ResNet-18 original, sem nenhum treino. Ela chama pasto de
"bulletproof vest" (53,9% de confiança) e floresta de "nematode". As 1000
classes de saída não servem para nada aqui. A dúvida é se as camadas internas
servem.

A expectativa comum é que as primeiras camadas de uma CNN aprendam coisas
genéricas, como borda e textura, e que as últimas aprendam combinações
específicas do domínio de origem. Se for assim, num domínio distante uma parte
da rede precisaria ser reaprendida. Quanto, a gente não sabia.

## 2. Objetivos

A pergunta do trabalho é: quanto de uma ResNet-18 pré-treinada em ImageNet
precisa ser adaptado para classificar imagens de satélite, e qual regime entrega
mais acurácia por parâmetro treinado?

Para responder, comparamos quatro regimes. Os três primeiros vão de adaptar
quase nada a adaptar tudo, e o quarto encadeia dois deles:

- linear probing, em que só uma cabeça linear nova é treinada;
- LoRA de posto 8 nas convoluções, que treina uma correção de baixo posto sobre
  os pesos congelados;
- fine-tuning completo, com a rede inteira treinável;
- LoRA seguido de fine-tuning completo: treinamos os adaptadores LoRA, fundimos
  a correção nos pesos da rede e fazemos fine-tuning completo a partir dali.

O linear probing funciona como piso (quanto o pré-treino entrega sozinho) e o
fine-tuning completo como teto. O LoRA é o meio-termo cuja eficiência a gente
queria medir.

O quarto regime não estava no plano original. Ele surgiu de uma sugestão do
professor depois que os três primeiros já tinham rodado. A pergunta dele é
outra. Não é sobre eficiência, é sobre ponto de partida: os pesos que saem do
LoRA são uma inicialização melhor para o fine-tuning completo do que os do
ImageNet?

## 3. Metodologia

### Dados

Usamos o EuroSAT na versão RGB: 27.000 imagens do Sentinel-2, 64×64 pixels, 10
classes de uso do solo (AnnualCrop, Forest, HerbaceousVegetation, Highway,
Industrial, Pasture, PermanentCrop, Residential, River, SeaLake). O dataset é
baixado pelo `torchvision` com `download=True`.

Não usamos o dataset inteiro. Sorteamos um split estratificado fixo de 2.000
imagens de treino (200 por classe), 1.000 de validação e 5.000 de teste, com
semente 42. O treino é pequeno de propósito. Transfer learning importa quando há
pouco dado rotulado, e com 27 mil imagens qualquer regime treinaria bem e as
diferenças sumiriam. O split fica salvo em `results/split.json` e os quatro
notebooks usam exatamente os mesmos índices.

### Modelo

O backbone é o `microsoft/resnet-18` pré-treinado em ImageNet. Existem ResNets
já ajustadas para o EuroSAT disponíveis publicamente, mas usar uma delas
invalidaria a pergunta, porque o modelo já teria visto a tarefa. A cabeça
original (512 → 1000) foi trocada por uma nova (512 → 10).

Os quatro regimes:

| Regime | O que treina | BatchNorm | Learning rate |
| --- | --- | --- | ---: |
| Linear probing | só a cabeça nova | congelado (estatísticas do ImageNet) | 1e-3 |
| LoRA r=8 | adaptadores nas 20 convoluções + cabeça | congelado | 1e-3 |
| Fine-tuning completo | a rede inteira | atualiza para o domínio novo | 1e-4 |
| LoRA → FT completo | etapa 1: igual ao LoRA r=8; etapa 2: a rede inteira | etapa 1 congelado; etapa 2 atualiza | 1e-3, depois 1e-4 |

No LoRA, cada convolução ganha uma correção W + B·A, com A e B de posto 8
(alpha 16, dropout 0,1), aplicada via `peft`. Os pesos originais ficam
congelados. Deixamos o BatchNorm congelado nele também, igual ao linear
probing. Sem isso, parte do ganho do LoRA poderia vir só das estatísticas do BN
se ajustando ao domínio novo, e não dos adaptadores.

O fine-tuning completo usa learning rate 10 vezes menor, porque ali os pesos
pré-treinados estão sendo ajustados, e um passo grande destruiria o que já
existe. No LoRA usamos o mesmo valor do linear probing porque os adaptadores
começam em zero.

O quarto regime depende de um detalhe do LoRA. A matriz adaptada,
W_adaptado = W_frozen + B·A, é uma matriz comum. Tem o mesmo formato de W e nada
nela indica que veio de uma fatoração. Então, depois de treinar os adaptadores,
dá para somar a correção B·A direto nos pesos, descartar os adaptadores e ficar
com uma ResNet-18 normal, só que com pesos diferentes dos do ImageNet. No `peft`
isso é o `merge_and_unload()`. A cabeça treinada vem junto.

A etapa 1 é idêntica ao experimento de LoRA: 15 épocas, learning rate 1e-3,
BatchNorm congelado. Depois da fusão, a etapa 2 é idêntica ao fine-tuning
completo: 15 épocas, learning rate 1e-4, todos os parâmetros destravados e o
BatchNorm treinando. A única diferença para o fine-tuning completo é o peso de
onde a rede parte. Para conferir que a fusão não muda nada, comparamos os logits
de um lote de validação antes e depois dela. A maior diferença foi 1,55e-05, e a
acurácia de validação ficou idêntica.

### Treino e avaliação

Os três primeiros regimes rodaram nas mesmas condições: 15 épocas, Adam sem
weight decay, batch 64, entropia cruzada. O quarto usa as mesmas condições em
cada etapa, mas soma 30 épocas no total. As imagens são ampliadas de 64×64 para 224×224 e
normalizadas com média e desvio do ImageNet, que é o pré-processamento que a
rede espera.

A técnica de regularização usada foi data augmentation, com
`RandomHorizontalFlip` e `RandomCrop` (224 pixels, padding de 16 com reflexão).
Ela foi aplicada somente no treino. Validação e teste usam sempre o transform
determinístico, só com resize e normalização. Augmentar a avaliação mudaria o
problema que está sendo medido.

O checkpoint usado em cada regime é o da melhor época na validação. No quarto
regime, é a melhor época da etapa 2. O conjunto de teste foi avaliado uma única
vez, no fim de cada notebook, sem nenhuma decisão tomada a partir dele. Além da
acurácia de teste, registramos a acurácia de treino medida sem augmentation
(para calcular o gap treino-teste), a acurácia por classe, a matriz de confusão
e o tempo de treino. Tudo rodou em CPU.

Os tempos precisam de uma ressalva, que só percebemos com o quarto regime. O
`ft_completo.ipynb` e o `lora.ipynb` rodaram ao mesmo tempo na mesma máquina,
dividindo a CPU, então os dois tempos estão inflados. Na etapa 1 do quarto
regime, o relógio do sistema andou para trás durante o treino e a medição saiu
negativa, então descartamos esse número. A etapa 2 rodou sozinha e é a única
medição de tempo limpa do projeto. Voltamos a isso na seção de resultados.

## 4. Resultados

Todos os números abaixo vêm de `results/ft_classico.json`,
`results/lora_r8.json`, `results/ft_completo.json` e `results/lora_then_ft.json`.

### Comparação geral

| Regime | Treináveis | % da rede | Melhor época | Val | Teste | Treino | Gap treino−teste | Tempo (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear probing | 5.130 | 0,05% | 15 | 0,913 | 0,9164 | 0,947 | +0,031 | 1.133 s |
| LoRA r=8 | 292.514 | 2,62% | 12 | 0,946 | 0,9470 | 0,985 | +0,038 | 4.429 s\* |
| Fine-tuning completo | 11.181.642 | 100% | 10 | 0,958 | 0,9644 | 0,999 | +0,035 | 2.808 s\* |
| LoRA → FT completo | 11.181.642 | 100% | 13 (etapa 2) | 0,965 | 0,9676 | 1,000 | +0,032 | 1.477 s (etapa 2) |

\* Medidos com os dois notebooks rodando ao mesmo tempo na mesma máquina. Os
dois números estão inflados pela disputa de CPU e não são comparáveis entre si
com precisão. A discussão de tempo mais abaixo explica.

No LoRA → FT completo, os treináveis da tabela são os da etapa 2. Na etapa 1
eram os mesmos 292.514 do LoRA. O tempo da etapa 1 foi descartado porque o
relógio do sistema voltou durante a medição.

![Comparação dos quatro regimes](results/comparacao.png)

O primeiro resultado é o que mais contrariou a nossa expectativa. Treinando só
5.130 parâmetros em cima de features congeladas, o linear probing chega a
0,9164 no teste. Mais de nove em cada dez imagens de satélite são classificadas
corretamente com features aprendidas em fotos de peixes, cachorros e carros. A
premissa de que essas features renderiam pouco num domínio tão diferente se
mostrou bem mais fraca do que achávamos. O que o ImageNet ensina de textura e
padrão local parece transferir mesmo quando o assunto da imagem muda por
completo.

Adaptar a rede ainda ajuda, mas o espaço que sobra é pequeno. Entre o piso
(0,9164) e o teto (0,9644) há 4,8 pontos. O LoRA fica em 0,9470 e recupera 64%
dessa distância usando 2,6% dos parâmetros. Em acurácia por parâmetro ele é o
mais eficiente dos dois regimes que adaptam o backbone.

Em tempo, o resultado foi o oposto. O LoRA foi o mais lento dos três regimes de
uma etapa só: 4.429 s na tabela, 58% a mais que o fine-tuning completo, que
treina 38 vezes mais parâmetros. Isso não é erro de implementação. O LoRA não
remove nada da rede, ele acrescenta módulos a ela. O forward passa pela
convolução original e pelo adaptador, e o backward continua atravessando a rede
inteira, porque existe adaptador até na primeira convolução e o gradiente
precisa chegar lá. O que o LoRA economiza é memória de otimizador (o Adam guarda
dois estados por parâmetro treinável) e tamanho do checkpoint, já que basta
salvar os adaptadores. Computação ele não economiza. Num modelo de 11 milhões
de parâmetros, em CPU e sem limite de memória, ele paga o custo extra e não
aproveita o benefício.

Os números exatos desse parágrafo, porém, não são medições limpas. A etapa 2 do
quarto regime fez 15 épocas de fine-tuning completo em 1.477 s. O
`ft_completo.ipynb` fez exatamente o mesmo trabalho, na mesma máquina, e
reportou 2.808 s. A razão é 1,90, que é o que se espera de dois processos
dividindo a CPU. E foi isso que aconteceu: rodamos o fine-tuning completo e o
LoRA ao mesmo tempo. Os 2.808 s e os 4.429 s estão os dois inflados pela
concorrência.

Dá para fazer uma correção aproximada. Se os primeiros 2.808 s do LoRA rodaram
dividindo a máquina e os cerca de 1.620 s restantes rodaram sozinhos, o LoRA
isolado levaria por volta de 2.808 / 1,90 + 1.620 ≈ 3.100 s. Contra os 1.477 s
do fine-tuning completo, ele seria 2,1 vezes mais lento, e não as 1,58 vezes que
a tabela sugere. A conclusão de que o LoRA foi o regime mais lento continua de
pé e fica até mais forte. O que não sobrevive é a precisão dos números.
Preferimos manter na tabela os tempos que medimos, marcados, em vez de
trocá-los por uma estimativa.

O gap treino-teste ficou parecido nos quatro, entre 3 e 4 pontos. O fine-tuning
completo chega a 0,999 no treino, ou seja, praticamente decora as 2.000
imagens, e mesmo assim generaliza melhor que os outros. As curvas também
mostram comportamentos diferentes. O fine-tuning completo estabiliza na
validação por volta da quarta época e tem o melhor ponto na décima. O LoRA
oscila mais e cai de 0,946 para 0,925 entre a época 12 e a 15, o que mostra que
o checkpoint pela validação fez diferença ali. O linear probing teve a melhor
época justamente na última, com a perda de validação ainda caindo.

### LoRA como ponto de partida

Antes de olhar o resultado do quarto regime, conferimos que ele começou de onde
devia. A etapa 1 reproduziu o `lora.ipynb` exatamente: melhor época 12,
validação 0,946. Nas curvas, as primeiras 15 épocas dele ficam em cima da curva
do LoRA. A fusão também não perdeu nada, como descrito na metodologia.

A partir daí, a inicialização faz diferença logo de cara. A primeira época da
etapa 2 já dá 0,960 na validação. O fine-tuning completo partindo do ImageNet
fazia 0,924 na primeira época, e o melhor dele em 15 épocas foi 0,958. Uma época
partindo dos pesos fundidos passa as quinze partindo do ImageNet.

Só que depois disso a curva não anda mais. Da época 2 à 15 da etapa 2, a
validação fica entre 0,939 e 0,965, com média 0,953 e sem tendência nenhuma. O
melhor ponto, 0,965, aparece na época 13, mas é um pico entre oscilações e não o
fim de uma subida.

No teste, o quarto regime fez 0,9676 contra 0,9644 do fine-tuning completo. São
16 imagens a mais em 5.000. O erro padrão de cada uma dessas estimativas é de
cerca de 0,0026, então a diferença entre as duas é menor que o ruído de medir
qualquer uma delas. Isso é empate, não ganho. A leitura que fazemos é que
treinar o LoRA antes encurta o caminho, mas não muda o destino. Faz sentido: o
fine-tuning completo tem liberdade para chegar em qualquer peso, e uma
inicialização melhor não abre nenhum lugar que ele não alcançasse sozinho.

Vale lembrar também que esse regime treinou 30 épocas no total, contra 15 dos
outros. Mesmo se a diferença no teste fosse real, parte dela poderia vir só
disso.

### Acurácia por classe

| Classe | Linear probing | LoRA r=8 | Fine-tuning completo | LoRA → FT completo | LoRA − probing | Completo − probing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AnnualCrop | 0,898 | 0,966 | 0,950 | 0,938 | +0,068 | +0,052 |
| Forest | 0,968 | 0,972 | 0,988 | 0,984 | +0,004 | +0,020 |
| HerbaceousVegetation | 0,926 | 0,982 | 0,948 | 0,980 | +0,056 | +0,022 |
| Highway | 0,844 | 0,938 | 0,976 | 0,968 | +0,094 | +0,132 |
| Industrial | 0,926 | 0,968 | 0,978 | 0,996 | +0,042 | +0,052 |
| Pasture | 0,912 | 0,954 | 0,968 | 0,962 | +0,042 | +0,056 |
| PermanentCrop | 0,860 | 0,786 | 0,932 | 0,900 | −0,074 | +0,072 |
| Residential | 0,968 | 0,988 | 0,984 | 0,992 | +0,020 | +0,016 |
| River | 0,912 | 0,928 | 0,958 | 0,968 | +0,016 | +0,046 |
| SeaLake | 0,950 | 0,988 | 0,962 | 0,988 | +0,038 | +0,012 |

![Acurácia por classe](results/por_classe.png)

A média esconde bastante coisa. O ganho da adaptação varia muito de classe para
classe.

Highway era a pior classe no linear probing (0,844) e foi a que mais ganhou com
o fine-tuning completo, chegando a 0,976. Pela matriz de confusão, o problema era
quase todo com River: 43 das 500 estradas eram classificadas como rio no linear
probing, contra 6 no fine-tuning completo. Faz sentido. Vistos de cima, uma
estrada e um rio são parecidos: uma faixa fina e comprida atravessando a
imagem, e as features congeladas do ImageNet não separam bem as duas. Foi
preciso destravar o backbone para a rede aprender a diferença.

PermanentCrop foi no sentido contrário. Sob LoRA ela piorou em relação a não
adaptar nada: caiu de 0,860 para 0,786, enquanto a média geral subia 3 pontos.
Os erros foram quase todos para HerbaceousVegetation (42 no linear probing, 63
no LoRA). Na mesma rodada HerbaceousVegetation subiu para 0,982, e o LoRA passou
a prever essa classe 581 vezes para 500 imagens reais. A nossa leitura é que a
fronteira entre as duas classes de vegetação se deslocou para o lado de
HerbaceousVegetation, uma classe ganhou e a outra pagou. O fine-tuning completo
não teve esse problema e levou PermanentCrop a 0,932. Esse resultado é um bom
motivo para não olhar só para a média. Quem escolhesse o LoRA pela acurácia
geral estaria aceitando, sem saber, uma piora numa classe específica.

O quarto regime mostra que esse vício não some quando o LoRA vira só o ponto de
partida. Comparamos o perfil de acurácia por classe dele com o dos outros. A
correlação com o perfil do LoRA é 0,856, e com o do fine-tuning completo é
0,768. O modelo final se parece mais com o lugar de onde saiu do que com o
regime que de fato rodou por último. PermanentCrop é o caso concreto. No
LoRA → FT completo ela termina em 0,900, acima dos 0,786 do LoRA mas abaixo dos
0,932 do fine-tuning completo. E 32 dos erros dela continuam indo para
HerbaceousVegetation, que o modelo prevê 540 vezes para 500 imagens reais. No
fine-tuning completo, a maior confusão de PermanentCrop nem era essa. É a mesma
patologia do LoRA, mais fraca, mas 15 épocas com a rede inteira destravada não
bastaram para apagar.

Também vale notar que o fine-tuning completo não ganha em todas as classes. O
LoRA ficou à frente em AnnualCrop, HerbaceousVegetation, Residential e SeaLake.
As diferenças são pequenas e vêm de uma rodada só, então não dá para tirar
muito disso. Mas mostram que o teto não é uniforme.

## 5. Conclusão

A resposta para "quanto precisa ser adaptado" acabou sendo: menos do que
esperávamos. O pré-treino em ImageNet sozinho, com uma cabeça linear treinada
em cima, já entrega 0,9164 num domínio visualmente muito distante. Adaptar o
backbone leva o resultado a 0,9644, um ganho real mas que cabe em 4,8 pontos.

Sobre qual regime rende mais por parâmetro, o LoRA r=8 é o mais eficiente
entre os que adaptam o backbone: 64% do ganho possível com 2,6% dos parâmetros.
Só que esse ganho de eficiência não virou economia de tempo. No nosso cenário
ele foi o regime mais lento, e a vantagem que ele oferece (memória e tamanho de
checkpoint) não era uma restrição para nós. Para um modelo pequeno como a
ResNet-18, com memória sobrando, o fine-tuning completo foi mais rápido e mais
preciso. Os tempos que medimos estão distorcidos porque dois experimentos
rodaram juntos, mas a correção deixa o LoRA ainda mais lento, por volta de 2,1
vezes o fine-tuning completo em vez de 1,58. O LoRA faria mais sentido num
modelo muito maior, ou quando for preciso guardar várias versões adaptadas do
mesmo backbone.

Usar o LoRA como aquecimento antes do fine-tuning completo também não mudou o
quadro. O quarto regime chegou a 0,9676 no teste, a melhor acurácia do projeto,
mas a diferença para o fine-tuning completo é de 16 imagens em 5.000 e cabe no
erro de medida. O que ele mudou foi a velocidade: uma época partindo dos pesos
fundidos já passa as quinze partindo do ImageNet. Ou seja, o LoRA antes encurta
o caminho e não muda o destino. E cobra um preço, porque a etapa 1 custa o mesmo
que um treino de LoRA inteiro.

O resultado por classe foi o mais informativo. A adaptação ajudou muito onde o
ImageNet não tinha nada parecido para oferecer, como estradas vistas de cima, e
num caso o LoRA atrapalhou uma classe enquanto melhorava a média. Essa piora em
PermanentCrop sobreviveu, atenuada, às 15 épocas de fine-tuning completo do
quarto regime. O modelo final herdou o perfil de erros da inicialização.
Comparar regimes só pela acurácia geral teria escondido tudo isso.

## 6. Limitações

Usamos uma única fonte de dados. O EuroSAT é limpo, balanceado e vem todo do
Sentinel-2 sobre a Europa. Não sabemos se as conclusões valem para outros
sensores, outras regiões ou outra resolução espacial.

As imagens têm 64×64 pixels e foram ampliadas para 224×224 para seguir o
pré-processamento do ImageNet. A ampliação não acrescenta informação nenhuma,
só custo de computação. É possível que parte do tempo de treino, e talvez parte
do comportamento das features, venha dessa escolha.

O linear probing foi cortado ainda melhorando. A melhor época foi a 15ª, a
última, com a perda de validação caindo até o fim. Fixamos 15 épocas para todos
para manter a comparação justa, mas isso significa que 0,9164 é um piso para
esse regime, e não o seu valor final. A distância entre ele e os outros pode
ser um pouco menor do que a tabela mostra.

Cada regime rodou uma vez só, com uma semente. As diferenças grandes, como a
entre linear probing e fine-tuning completo, provavelmente se mantêm. As
pequenas, como as diferenças por classe entre LoRA e fine-tuning completo, podem
ser ruído e precisariam de várias repetições para serem confirmadas. A queda de
PermanentCrop no LoRA é grande (37 imagens a menos), mas também vem de uma
rodada só. O mesmo vale para o quarto regime. A vantagem dele no teste é menor
que o erro padrão, e a herança do perfil por classe, embora consistente nas
correlações, foi observada numa única execução de cada lado.

O quarto regime também não é uma comparação de mesmo orçamento. Ele treinou 30
épocas no total, os outros 15. Por isso comparamos a etapa 2 com o fine-tuning
completo, que é o recorte em que o número de épocas bate, mas não testamos um
fine-tuning completo de 30 épocas partindo do ImageNet.

Os tempos de treino não são medições limpas. O fine-tuning completo e o LoRA
rodaram ao mesmo tempo na mesma máquina, e os 2.808 s e os 4.429 s da tabela
estão inflados pela divisão da CPU. A estimativa de cerca de 3.100 s para o
LoRA sozinho é uma conta aproximada, não uma medição. O tempo da etapa 1 do
quarto regime foi perdido porque o relógio do sistema voltou durante o treino.
A única medição limpa é a da etapa 2, 1.477 s. Para comparar tempos de verdade
seria preciso rodar cada regime sozinho, de preferência mais de uma vez.

Os learning rates não foram ajustados por busca. Usamos 1e-3 no linear probing
e no LoRA e 1e-4 no fine-tuning completo, valores comuns para cada caso, mas não
testamos alternativas. O posto do LoRA também ficou fixo em 8. Outro posto, ou
aplicar o LoRA só nas camadas finais, poderia mudar tanto a acurácia quanto o
tempo de treino.
