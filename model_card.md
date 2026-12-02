# Model card: ResNet-18 para uso do solo no EuroSAT (LoRA → FT completo)

Seguimos a estrutura proposta por Mitchell et al. (2019), *Model Cards for Model
Reporting*.

## Detalhes do modelo

Desenvolvido por João Lucas Brasileiro e Enrico Berto, como projeto final de
Machine Learning no Insper, 2026/2.

É um classificador de imagens de satélite em 10 classes de uso do solo. A
arquitetura é uma ResNet-18 (`microsoft/resnet-18`, pré-treinada em ImageNet)
com a cabeça original trocada por uma nova de 512 → 10. São 11.181.642
parâmetros.

O modelo documentado aqui é o do regime que chamamos de LoRA → FT completo, que
teve a maior acurácia de teste do projeto (0,9676). Ele foi treinado em duas
etapas:

1. LoRA de posto 8 (alpha 16, dropout 0,1) nas 20 convoluções, mais a cabeça
   nova, com o resto da rede e o BatchNorm congelados. 15 épocas, Adam, learning
   rate 1e-3.
2. Fusão dos adaptadores nos pesos com `merge_and_unload()` do `peft`. Como
   W + B·A é uma matriz comum, o resultado é uma ResNet-18 normal, sem módulos
   extras. Depois disso, fine-tuning completo com todos os parâmetros
   destravados e o BatchNorm treinando. 15 épocas, Adam, learning rate 1e-4.

O checkpoint é o da melhor época da etapa 2 na validação (época 13). Batch 64,
sem weight decay, data augmentation com `RandomHorizontalFlip` e `RandomCrop`
só no treino. Semente 42.

Comparamos esse modelo com outros três regimes, treinados no mesmo split e com
as mesmas transforms: linear probing (só a cabeça), LoRA r=8 sozinho e
fine-tuning completo partindo do ImageNet. Os detalhes estão em `relatorio.md`.

## Uso pretendido

O modelo foi feito para estudo. Ele existe para responder uma pergunta sobre
transfer learning: quanto de uma rede pré-treinada em ImageNet precisa ser
adaptado para funcionar em imagem de satélite. Serve para reproduzir e discutir
os resultados do projeto, e como ponto de partida para experimentos parecidos.

Não é um modelo para produção. Classificação de uso do solo alimenta decisões
reais, como fiscalização ambiental e tributação rural. Um erro ali pode virar
multa, autuação ou imposto cobrado errado. Este modelo não deve ser usado em
nenhuma dessas decisões sem revisão humana de cada caso, e mesmo com revisão
ele precisaria antes ser validado nos dados da região e do sensor em questão.

Também não deve ser usado fora do recorte em que foi treinado: imagens RGB do
Sentinel-2, sobre a Europa, nas 10 classes do EuroSAT. Uma imagem de outra
classe vai receber uma das 10 classes mesmo assim, porque o modelo não tem
opção de "nenhuma das anteriores".

## Fatores

O fator que mais importa é a classe. O erro não é uniforme e se concentra nas
classes de vegetação, que são visualmente parecidas vistas de cima.
PermanentCrop é a pior classe (0,900), e AnnualCrop também fica abaixo da média
(0,938). Quem usa o modelo precisa olhar a acurácia por classe e não só a
geral.

Outros fatores que não conseguimos avaliar, porque o dataset não varia neles:
região geográfica, sensor, resolução espacial, estação do ano, cobertura de
nuvens. Todas as imagens vêm do Sentinel-2 sobre a Europa.

## Métricas

Usamos acurácia no teste como métrica principal, porque o conjunto de teste é
balanceado (500 imagens por classe). Reportamos também a acurácia por classe, a
matriz de confusão e o gap entre acurácia de treino (sem augmentation) e de
teste, como indicador de overfitting.

Com 5.000 imagens de teste, o erro padrão da acurácia é de cerca de 0,0026.
Diferenças menores que isso entre dois modelos não devem ser lidas como ganho.

## Dados de avaliação

EuroSAT RGB, baixado pelo `torchvision`. Usamos 5.000 imagens de teste (500 por
classe) e 1.000 de validação, sorteadas num split estratificado fixo com
semente 42 e salvas em `results/split.json`. O teste foi avaliado uma única
vez, no fim do treino. Nenhuma decisão de treino foi tomada a partir dele.

As imagens nativas têm 64×64 pixels e são ampliadas para 224×224 e
normalizadas com média e desvio do ImageNet, que é o que a rede espera. A
ampliação não acrescenta informação.

## Dados de treino

2.000 imagens do mesmo EuroSAT RGB, 200 por classe, do mesmo split
estratificado. O treino é pequeno de propósito, para simular o cenário de pouco
dado rotulado em que transfer learning faz diferença. O pré-processamento é o
mesmo da avaliação, com augmentation só no treino.

O dataset é uma fonte só: Sentinel-2, Europa, imagens limpas e balanceadas. Ele
não representa a distribuição de classes de nenhuma região real.

## Análise quantitativa

Resultados gerais, no conjunto de teste:

| Regime | Treináveis | Teste | Gap treino−teste | Tempo (CPU) |
| --- | ---: | ---: | ---: | ---: |
| Linear probing | 5.130 | 0,9164 | +0,031 | 1.133 s |
| LoRA r=8 | 292.514 | 0,9470 | +0,038 | 4.429 s\* |
| Fine-tuning completo | 11.181.642 | 0,9644 | +0,035 | 2.808 s\* |
| LoRA → FT completo (este modelo) | 11.181.642 | 0,9676 | +0,032 | 1.477 s (etapa 2) |

\* Medidos com os dois notebooks rodando ao mesmo tempo na mesma máquina.

A diferença entre este modelo e o fine-tuning completo é de 16 imagens em 5.000,
menor que o erro padrão. Na prática os dois empatam. A vantagem que medimos do
LoRA antes foi de velocidade de convergência: a primeira época da etapa 2 já dá
0,960 na validação, contra 0,958 do melhor das 15 épocas do fine-tuning completo
partindo do ImageNet.

Acurácia por classe deste modelo:

| Classe | Acurácia |
| --- | ---: |
| AnnualCrop | 0,938 |
| Forest | 0,984 |
| HerbaceousVegetation | 0,980 |
| Highway | 0,968 |
| Industrial | 0,996 |
| Pasture | 0,962 |
| PermanentCrop | 0,900 |
| Residential | 0,992 |
| River | 0,968 |
| SeaLake | 0,988 |

O ponto fraco é PermanentCrop. Das 50 imagens dessa classe que o modelo erra,
32 vão para HerbaceousVegetation. O modelo prevê HerbaceousVegetation 540 vezes
para 500 imagens reais. Esse viés vem da etapa de LoRA, em que PermanentCrop
tinha caído para 0,786, e sobreviveu atenuado ao fine-tuning completo. O perfil
por classe deste modelo correlaciona 0,856 com o do LoRA e 0,768 com o do
fine-tuning completo. O fine-tuning completo partindo do ImageNet chega a 0,932
nessa classe, então para quem se importa com PermanentCrop ele é a escolha
melhor.

Sobre os tempos: o fine-tuning completo e o LoRA foram executados
simultaneamente, então os 2.808 s e os 4.429 s estão inflados pela divisão da
CPU. A etapa 2 deste modelo fez o mesmo trabalho do fine-tuning completo
sozinha, em 1.477 s, e é a única medição limpa. Pela nossa estimativa, o LoRA
sozinho levaria por volta de 3.100 s, 2,1 vezes o fine-tuning completo. O tempo
da etapa 1 deste modelo foi descartado porque o relógio do sistema voltou
durante a medição. Como a etapa 1 é o mesmo trabalho do LoRA, o custo total de
treinar este modelo é bem maior que o do fine-tuning completo sozinho, para uma
acurácia empatada.

## Considerações éticas

As imagens são de satélite com 10 m por pixel e não identificam pessoas. O
risco não está nos dados, está no uso. Mapas de uso do solo são usados para
fiscalizar desmatamento, conceder ou negar crédito rural, calcular imposto
sobre terra e planejar ocupação urbana. Um classificador que confunde duas
classes de vegetação de forma sistemática, como este confunde PermanentCrop com
HerbaceousVegetation, pode produzir erros que caem sempre sobre o mesmo tipo de
propriedade. Num processo automatizado, esse erro sistemático vira injustiça
sistemática.

Por isso o modelo não deve tomar decisões sozinho em nenhum desses contextos. Se
for usado, deve ser como triagem, com revisão humana de cada caso e com a
acurácia por classe conhecida por quem revisa.

O modelo também não foi testado fora da Europa. Usar ele em outra região, com
outra agricultura e outra paisagem, sem validação local, seria aplicar um
número que não foi medido ali.

## Limitações e recomendações

O dataset é uma fonte só (Sentinel-2, Europa), limpo e balanceado. As
conclusões valem para esse recorte. Outros sensores, outras regiões e outra
resolução podem dar resultados bem diferentes.

As imagens nativas são 64×64 e foram ampliadas para 224×224. Isso não
acrescenta informação e aumenta o custo de computação.

Cada regime rodou uma vez só, com uma semente. A diferença entre este modelo e
o fine-tuning completo é menor que o erro de medida, e precisaria de várias
repetições para ser confirmada ou descartada.

Este modelo treinou 30 épocas no total, e o fine-tuning completo 15. Não
testamos um fine-tuning completo de 30 épocas partindo do ImageNet.

Os tempos de treino reportados não são medições limpas, pelos motivos descritos
na análise quantitativa. A conclusão de que o LoRA é o regime mais lento
sobrevive, mas os números exatos não devem ser usados como referência.

Os learning rates e o posto do LoRA não foram ajustados por busca.

Se a ideia for usar algo parecido com dados reais, recomendamos validar no
sensor e na região de interesse, olhar a matriz de confusão das classes de
vegetação com atenção e considerar o fine-tuning completo direto, que empata em
acurácia, é mais barato de treinar e erra menos em PermanentCrop.
