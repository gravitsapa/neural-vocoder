# Neural Vocoder

Вокодер HiFi-GAN для восстановления речи из mel-спектрограмм. В качестве акустической модели для построения спектрограммы из текста используется Tacotron 2.

Демо-ноутбук для Google Colab - [demo.ipynb](demo.ipynb).

## Установка

После клонирования все команды выполняются из корня репозитория.

```bash
git clone --branch main https://github.com/gravitsapa/neural-vocoder.git
cd neural-vocoder
conda create -n vocoder -c conda-forge python=3.12
conda activate vocoder
python -m pip install -r requirements.txt
```

## Использование

### Скачивание весов

```bash
python download_resources.py
```

Скрипт скачивает финальный чекпоинт HiFi-GAN в `saved/model_best.pth` и загружает веса Tacotron 2 в кэш PyTorch. При первом запуске синтеза с метрикой UTMOS её веса скачиваются автоматически.

### Воспроизведение обучения

Для логирования в Comet настройте переменную окружения `COMET_API_KEY`. 

```bash
python train.py --config-name=train_hifi_gan_v1
python train.py --config-name=train_hifi_gan_v1_teacher_forcing
```

Первый конфиг обучает HiFi-GAN 200 эпох. Второй загружает `saved/hifi-gan-v1-train-200-epochs/checkpoint-epoch200.pth` и дообучает вокодер ещё 50 эпох с замороженным Tacotron 2. Итоговый чекпоинт эксперимента - `saved/hifi-gan-v1-finetuning/checkpoint-epoch50.pth`.

### Синтез на кастомном датасете

Передайте публичную ссылку Яндекс Диска на ZIP-архив. Каталог назначения должен быть новым. Если ссылка ведёт на общую папку, укажите путь к архиву внутри неё аргументом `--path '/имя_архива.zip'`.

```bash
python download_data.py 'https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww' data/eval/
```

Структура каталога датасета:

```text
data/eval/test_data/
  transcriptions/
    ut1.txt
    ut2.txt
```

```bash
python synthesize.py \
  datasets.test.dataset_dir=data/eval/test_data \
  trainer.from_pretrained=saved/model_best.pth \
  save_path=outputs/eval/test_data
```

В `outputs/eval/test_data/test/wavs/` сохраняются WAV с теми же идентификаторами, что у файлов транскрипций. Спектрограммы сохраняются в `outputs/eval/test_data/test/`, а средний UTMOS22 Strong - в `outputs/eval/test_data/metrics.json` в поле `test.utmos22_strong`.

### Синтез по тексту

```bash
python synthesize.py \
  'text="This is a test of the neural vocoder."' \
  trainer.from_pretrained=saved/model_best.pth \
  save_path=outputs/prompt
```

Аудио сохраняется в `outputs/prompt/prompt/wavs/prompt.wav`. Оценка UTMOS сохраняется в `outputs/prompt/metrics.json`.

## Логи обучения

- [Базовое обучение HiFi-GAN, 200 эпох](https://www.comet.com/gravitsapa/neural-vocoder/tte3f61ru19kczih9o0ln0xq1j8wiikp).
- [Дообучение с teacher forcing, 50 эпох](https://www.comet.com/gravitsapa/neural-vocoder/78lawitdzk7qlmd7rdb7vyw5pf1o8fb0).

## Шаблон

Репозиторий основан на [шаблоне проекта PyTorch](https://github.com/Blinorot/pytorch_project_template).

## Лицензия

Проект распространяется по лицензии [MIT](LICENSE).
