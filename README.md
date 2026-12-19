# rodoviasCV

Projeto de estudo e prática de visão computacional aplicado a rodovias, com detecção e anotação de objetos em imagens e vídeos.

## O que o projeto faz

- Analisa vídeos com OpenCV e modelos YOLO (`analyze_video.py`, `analyze_video_yolo5.py`, `analyze_video_yolo5_pt.py`, `analyze_video_recriar.py`).
- Inclui integração com Roboflow (`analyze_video_roboflow.py`) e pesos YOLOv5 (`yolov5n.pt`, `yolov5s.pt`).
- Inclui scripts de apoio (`main.py`, `teste.py`, `gerador.py`), vídeos de exemplo (`sample_video.mp4`, `video.mp4`) e resultado (`output_video.mp4`).

## Tecnologias

- Python
- OpenCV
- YOLOv5
- Roboflow

## Como executar

Instale as dependências de `requirements.txt` e execute um script de análise, por exemplo:

```bash
pip install -r requirements.txt
python analyze_video_yolo5.py
```

## Estrutura

- `analyze_video*.py` — scripts de análise de vídeo
- `main.py`, `teste.py`, `gerador.py` — scripts de apoio
- `requirements.txt` — dependências
- `yolov5n.pt`, `yolov5s.pt` — pesos dos modelos
