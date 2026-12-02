ingest:     python -m src.ingestion
preprocess: python -m src.preprocessing
score:      python -m src.scoring
study:      python -m src.event_study
all: ingest preprocess score study