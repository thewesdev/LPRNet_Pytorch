# LPRNet para placas brasileiras

Esta versão adapta o LPRNet para reconhecer placas brasileiras do padrão
legado e Mercosul usando o dataset RodoSol ALPR.

## Dataset

O treinamento usa as categorias `cars-br` e `cars-me` do RodoSol. As imagens
são quadros completos da rodovia; o carregador lê a placa e seus quatro cantos
nos arquivos `.txt` e retifica a região da placa para `94 x 24` pixels. As
categorias de motocicletas são ignoradas.

Por padrão, o projeto procura o dataset em `datasets/RodoSol-ALPR`, relativo à
pasta do repositório. Essa pasta deve conter `split.txt` e `images/`. Para usar
outra localização, configure a variável `RODOSOL_DATASET_ROOT` ou passe
`--dataset_root` aos scripts. O split oficial das duas categorias de carros
fornece 4.000 imagens para treinamento, 2.000 para validação e 4.000 para teste.

Os rótulos vêm do campo `plate:` das anotações. O alfabeto do modelo contém os
dígitos `0–9`, as letras `A–Z` e uma classe extra reservada ao blank do CTC.
Os dois padrões brasileiros têm sete caracteres. Os checkpoints chineses
anteriores não são compatíveis com este alfabeto; o treinamento começa do zero
e grava o novo modelo em `weights/brazil/`.

## Instalação

Use Python 3.12.

PowerShell:

```powershell
python -m pip install -r requirements.txt
```

Linux:

```bash
python3.12 -m pip install -r requirements.txt
```

## Treinamento

Com o dataset em `datasets/RodoSol-ALPR`, treine usando CUDA quando disponível.

PowerShell:

```powershell
python train_LPRNet.py
```

Linux:

```bash
python3.12 train_LPRNet.py
```

Se o dataset estiver em outra pasta, configure a variável de ambiente. Troque
o caminho de exemplo pela localização do dataset no seu computador.

PowerShell:

```powershell
$env:RODOSOL_DATASET_ROOT = "C:\seu\caminho\RodoSol-ALPR"
python train_LPRNet.py
```

Linux:

```bash
export RODOSOL_DATASET_ROOT="/seu/caminho/RodoSol-ALPR"
python3.12 train_LPRNet.py
```

### Treinar somente na CPU

Use `--cuda false` para desativar CUDA. `--num_workers 0` evita processos
adicionais de carregamento e é uma configuração simples para execução local.

PowerShell:

```powershell
python train_LPRNet.py --cuda false --num_workers 0
```

Linux:

```bash
python3.12 train_LPRNet.py --cuda false --num_workers 0
```

O treino usa `training` e acompanha a acurácia em `validation`. O checkpoint
final fica em `weights/brazil/Final_LPRNet_model.pth`. Ajuste épocas, batch e
taxa de aprendizado pela linha de comando; use `python train_LPRNet.py --help`
(PowerShell) ou `python3.12 train_LPRNet.py --help` (Linux) para listar as opções.

## Avaliação

Depois do treinamento, avalie no split oficial `testing`:

PowerShell:

```powershell
python test_LPRNet.py
```

Linux:

```bash
python3.12 test_LPRNet.py
```

O script carrega por padrão `weights/brazil/Final_LPRNet_model.pth` e usa o
mesmo `RODOSOL_DATASET_ROOT`. Também aceita `--dataset_root` para definir um
caminho diferente. Para testar diretórios de placas já recortadas, passe-os em
`--test_img_dirs`; nesse modo, o rótulo é lido do nome do arquivo, antes do
primeiro `-` ou `_`.

Para uma imagem individual, passe `--image`. O modo padrão
`--input_mode annotation` retifica um quadro completo do RodoSol usando os
cantos do arquivo `.txt`. Use `--input_mode cropped` para uma placa recortada
que ainda precisa ser redimensionada para `94 x 24`, ou
`--input_mode resized` se ela já estiver exatamente nesse tamanho. O script
salva o recorte usado como entrada do modelo e imprime o caminho do arquivo.

PowerShell:

```powershell
python test_LPRNet.py --image .\placa-recortada.jpg --input_mode cropped --cuda false
python test_LPRNet.py --image .\placa-94x24.png --input_mode resized --cuda false
```

Linux:

```bash
python3.12 test_LPRNet.py --image ./placa-recortada.jpg --input_mode cropped --cuda false
python3.12 test_LPRNet.py --image ./placa-94x24.png --input_mode resized --cuda false
```

### Avaliar o arquivo ONNX

O script `test_onnx.py` executa o modelo exportado com ONNX Runtime e informa a
acurácia exata de placa no split `testing`. Ele usa automaticamente CUDA quando
o ONNX Runtime instalado oferece esse provider; caso contrário, usa CPU. Instale
o ONNX Runtime com pip antes de avaliar o modelo.

PowerShell:

```powershell
python -m pip install onnxruntime
python test_onnx.py --onnx_model ".\weights\brazil\lprnet.onnx" --dataset_root "C:\seu\caminho\RodoSol-ALPR"
```

Linux:

```bash
python3.12 -m pip install onnxruntime
python3.12 test_onnx.py --onnx_model ./weights/brazil/lprnet.onnx --dataset_root /seu/caminho/RodoSol-ALPR
```

Para forçar CPU, acrescente `--provider cpu`; para exigir CUDA, use
`--provider cuda`. Sem `--dataset_root`, o script usa o caminho padrão ou a
variável `RODOSOL_DATASET_ROOT`.

Para testar uma imagem individual, passe `--image`. O modo padrão
`--input_mode annotation` retifica um quadro completo do RodoSol usando os
cantos do arquivo `.txt`. Para uma placa já recortada, use
`--input_mode cropped` para redimensioná-la para `94 x 24`, ou
`--input_mode resized` se ela já estiver exatamente nesse tamanho. O script
salva o recorte/tensor de imagem usado e imprime o caminho do arquivo.

PowerShell, placa recortada que ainda precisa ser redimensionada:

```powershell
python test_onnx.py --onnx_model .\weights\brazil\lprnet.onnx --image .\placa-recortada.jpg --input_mode cropped --provider cpu
```

PowerShell, placa recortada já em `94 x 24`:

```powershell
python test_onnx.py --onnx_model .\weights\brazil\lprnet.onnx --image .\placa-94x24.png --input_mode resized --provider cpu
```

Linux:

```bash
python3.12 test_onnx.py --onnx_model ./weights/brazil/lprnet.onnx --image ./placa-recortada.jpg --input_mode cropped --provider cpu
python3.12 test_onnx.py --onnx_model ./weights/brazil/lprnet.onnx --image ./placa-94x24.png --input_mode resized --provider cpu
```

## Desempenho

Resultados no split `testing` do RodoSol ALPR (4.000 imagens de carros, placas
legado e Mercosul), usando o checkpoint brasileiro treinado e execução na CPU:

| Backend | Acurácia exata da placa | Placas corretas | Tempo médio de avaliação |
| --- | ---: | ---: | ---: |
| PyTorch (`--cuda false`) | 95,275% | 3.811 / 4.000 | 17,52 ms/imagem |
| ONNX Runtime (`CPUExecutionProvider`) | 95,25% | 3.810 / 4.000 | Não medido |

O tempo do PyTorch é o tempo total reportado pelo script de avaliação dividido
pelo número de imagens; inclui carregamento e pré-processamento dos dados, não
é um benchmark isolado da inferência do modelo. A execução ONNX reportou a
acurácia, mas não o tempo. A diferença de uma imagem entre as acurácias pode
decorrer de diferenças numéricas ou do runtime. Como as especificações do
hardware não foram registradas, considere estes resultados uma referência
desta execução, não um benchmark independente do hardware.

## Exportação ONNX

PowerShell:

```powershell
python -m pip install onnx onnxscript onnxruntime
python export_onnx.py --pretrained_model ./weights/brazil/Final_LPRNet_model.pth --output ./weights/brazil/lprnet.onnx
```

Linux:

```bash
python3.12 -m pip install onnx onnxscript onnxruntime
python3.12 export_onnx.py --pretrained_model ./weights/brazil/Final_LPRNet_model.pth --output ./weights/brazil/lprnet.onnx
```

## Origem e créditos

Este checkout adapta a versão mantida por
[ithmz](https://github.com/ithmz/LPRNet_Pytorch), que se identifica como fork
do projeto original [sirius-ai](https://github.com/sirius-ai/LPRNet_Pytorch).
O histórico local contém commits de manutenção atribuídos a `thomast` e commits
originais de `sirius-ai`. As mudanças brasileiras e o carregador do RodoSol são
adaptações deste repositório. O código upstream está sob Apache-2.0; a licença
está incluída em `LICENSE`.

O RodoSol ALPR foi publicado por Laroca et al. Consulte `citation.bib` na pasta
do dataset ou a [página do dataset](https://github.com/raysonlaroca/rodosol-alpr-dataset)
para os detalhes e a citação bibliográfica.

## Referências

1. Zherzdev, Sergey, and Alexey Gruzdev. “LPRNet: License Plate Recognition via Deep Neural Networks.” arXiv:1806.10447 (2018). [arXiv](https://arxiv.org/abs/1806.10447).
2. Laroca, R.; Cardoso, E. V.; Lucio, D. R.; Estevam, V.; Menotti, D. “On the Cross-Dataset Generalization in License Plate Recognition.” *Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)*, 2022, pp. 166–178. [DOI: 10.5220/0010846800003124](https://doi.org/10.5220/0010846800003124).
