# Transfer learning em domínio distante
 
Quanto de uma rede pré-treinada em ImageNet precisa ser adaptado para classificar
imagens de satélite, e qual regime entrega mais acurácia por parâmetro treinado?
 
Projeto final da disciplina de Machine Learning — Insper, 2026/2.
 
---
 
## A pergunta
 
Redes pré-treinadas em ImageNet são o ponto de partida padrão em visão
computacional. Só que o ImageNet é feito de fotografias de objetos, animais e
cenas do cotidiano, e imagem de satélite não se parece com nada disso: é vista
de cima, não tem objeto centralizado, e o que distingue uma classe da outra é
textura e padrão espacial em vez de forma.
 
As primeiras camadas de uma CNN aprendem coisas genéricas — borda, canto,
textura — que valem para qualquer imagem. As últimas aprendem combinações
específicas do domínio de origem, do tipo "orelha de cachorro" ou "roda de
carro", que não existem numa foto aérea de plantação.
 
Daí a pergunta, em duas partes: quanto do pré-treino ainda serve num domínio
distante, e qual a forma mais barata de adaptar o que não serve?
 
## Os dados
 
[EuroSAT](https://github.com/phelber/EuroSAT): 27.000 imagens de satélite
Sentinel-2, RGB, 64×64, em 10 classes de uso do solo. Baixa automaticamente
pelo `torchvision`, sem conta nem download manual.
 
Split estratificado fixo, com a mesma semente nos três experimentos:
**2.000 treino · 1.000 validação · 5.000 teste**, 200 imagens de treino por
classe. O treino é limitado de propósito — transfer learning existe para o
regime de pouco dado, e com as 27 mil imagens completas qualquer arquitetura
treina bem e a pergunta perde o sentido.
 
O split é salvo em `results/split.json` e reaproveitado pelos três notebooks.
Como é gerado a partir da semente, ele também se reproduz idêntico em outra
máquina.
 
## Os três regimes
 
Backbone: `microsoft/resnet-18`, pré-treinado em **ImageNet**, nunca em EuroSAT.
Existem modelos já fine-tunados em EuroSAT disponíveis publicamente, e usar um
deles invalidaria a pergunta, porque o modelo já teria visto a tarefa que
queremos medir.
 
| Regime | O que treina | Notebook |
| --- | --- | --- |
| Linear probing | só a cabeça nova (512 → 10) | `ft_classico.ipynb` |
| LoRA r=8 | adaptadores de posto 8 nas 20 convoluções + cabeça | `lora.ipynb` |
| Fine-tuning completo | a rede inteira, BatchNorm incluído | `ft_completo.ipynb` |
 
O LoRA congela os pesos originais e aprende uma correção fatorada, W + B·A, com
A e B de posto baixo. A aposta é que a adaptação necessária para mudar de
domínio não precise de todos os graus de liberdade da matriz original.
 
Para que a comparação isole o efeito do LoRA, o BatchNorm é mantido congelado
nele, igual ao linear probing. Sem isso, parte de qualquer ganho viria das
estatísticas do BN se adaptando, e não dos adaptadores.
 
**Regularização:** data augmentation com `RandomHorizontalFlip` e `RandomCrop`,
aplicado somente no treino. A avaliação usa sempre o transform determinístico —
augmentar o teste mediria um problema diferente do que está sendo reportado.
 
**Protocolo:** 15 épocas, Adam, batch 64, imagens em 224×224 com a normalização
do ImageNet. O checkpoint é escolhido pela melhor época na **validação**; o
teste é avaliado uma única vez, no fim de cada notebook.
 
## Resultados
 
| Regime | Treináveis | % da rede | Teste | Gap treino−teste | Tempo (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear probing | 5.130 | 0,05% | 0,9164 | +0,0306 | 1.133 s |
| LoRA r=8 | 292.514 | 2,62% | 0,9470 | +0,0380 | 4.429 s |
| Fine-tuning completo | 11.181.642 | 100% | **0,9644** | +0,0346 | 2.808 s |
 
Três leituras:
 
**O pré-treino sozinho já resolve quase tudo.** Com 5.130 parâmetros treinados
sobre features congeladas, o linear probing chega a 0,9164. A premissa inicial
do projeto, de que features de fotografia de objetos renderiam pouco em imagem
de satélite, se mostrou mais fraca do que esperávamos: o ImageNet ensina
textura e padrão espacial, e isso transfere bem mesmo com o assunto mudando
completamente.
 
**O LoRA entrega acurácia por parâmetro, mas não tempo.** Ele recupera 64% da
distância entre o piso e o teto usando 2,6% dos parâmetros, ficando 1,7 ponto
abaixo do fine-tuning completo. Só que foi o **mais lento** dos três, 58% acima
do fine-tuning completo. Não é anomalia: o LoRA acrescenta módulos à rede em vez
de removê-los, e o backward continua percorrendo tudo, porque há adaptador até
na primeira camada. A economia do LoRA é de memória de otimizador e de tamanho
de checkpoint, não de computação. Num modelo de 11 milhões de parâmetros, em
CPU, sem restrição de memória, ele paga o custo sem coletar o benefício.
 
**O ganho da adaptação não é uniforme entre classes.** Highway era a pior classe
no linear probing (0,844) e teve o maior ganho com fine-tuning completo (0,976).
Estrada vista de cima é uma estrutura linear fina que não existe como conceito no
ImageNet, então bastou destravar a rede para ela aprender. Já PermanentCrop
continua difícil em todos os regimes, e no LoRA chegou a **piorar** em relação a
não adaptar nada (0,786 contra 0,860) — a confusão ali é genuína, entre classes
de vegetação visualmente parecidas, e adaptação parcial reorganizou os erros em
vez de reduzi-los.
 
## Como rodar
 
```bash
pip install -r requirements.txt
```
 
Na ordem: `ft_classico.ipynb` → `ft_completo.ipynb` → `lora.ipynb` →
`comparacao.ipynb`. O primeiro gera o `results/split.json` que os outros
reaproveitam; se faltar, cada um regenera idêntico a partir da semente.
 
Os tempos da tabela são de CPU. Numa GPU os três caem para poucos minutos. Em
Windows, mantenha `num_workers=0` — workers de DataLoader quebram com a classe
`Wrap` definida dentro do notebook.
 
## Estrutura
 
```
.
├── exploracao.ipynb       # EuroSAT e o teste da ResNet crua no domínio novo
├── ft_classico.ipynb      # linear probing
├── ft_completo.ipynb      # fine-tuning completo
├── lora.ipynb             # LoRA r=8
├── comparacao.ipynb       # agrega os três JSON e gera tabela e gráficos
├── results/               # split.json + um JSON e um PNG por experimento
├── relatorio.pdf
├── model_card.md
├── requirements.txt
└── README.md
```
 
## Requisitos
 
```
torch
torchvision
transformers
peft
scikit-learn
matplotlib
numpy
pandas
```
 
## Limitações
 
O EuroSAT é limpo, balanceado e de uma única fonte (Sentinel-2, Europa). As
conclusões valem para esse recorte e não devem ser generalizadas para outros
sensores, outras regiões ou outra resolução.
 
As imagens nativas são 64×64 e foram ampliadas para 224×224 para bater com o
pré-processamento do ImageNet. Isso não acrescenta informação, só custo de
computação, e é uma escolha discutível.
 
O treino foi fixado em 15 épocas para manter a comparação justa, mas o linear
probing ainda estava melhorando na última época, enquanto o fine-tuning completo
havia estabilizado na décima. O número do linear probing é, portanto, um piso.
 
Cada regime foi rodado uma única vez, com uma semente. As diferenças entre os
três são grandes o bastante para sobreviver a isso, mas a comparação entre
variantes próximas pediria repetições.
 
Mais detalhes em `model_card.md`.
 
## Vídeo
 
[link para o vídeo de 5 minutos]
 
## Autores
 
[João Lucas Brasileiro] e [Enrico Berto]
 