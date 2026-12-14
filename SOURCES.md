# Sources and redistribution notes

## Street geometry and historical accessibility observations

The D.C. extract uses the Project Sidewalk Streets and Raw Labels APIs. Bounding box in west, south, east, north order is [-77.049, 38.902, -77.037, 38.911]. The import retains complete open street segments, filters way types and annotations, joins by street_edge_id, and removes user identifiers. Source IDs and geometry remain in the normalized JSON. Preview API formats may change. [Street data](https://sidewalk-dc.cs.washington.edu/v3/api-docs/streets) · [Label data](https://sidewalk-dc.cs.washington.edu/v3/api-docs/rawLabels)

Street geometry and OSM attributes © OpenStreetMap contributors. The derived street database is available under ODbL 1.0. Elevation-derived fields use USGS 3DEP where indicated by the grade_source field. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)

Accessibility observations come from Project Sidewalk contributors and the University of Washington Makeability Lab. Cite Saha et al., *Project Sidewalk: A Web-based Crowdsourcing Tool for Collecting Sidewalk Accessibility Data At Scale*, CHI 2019. Observation counts in the package are counts of raw reports and can include multiple reports of one feature. [Project Sidewalk terms](https://sidewalk-dc.cs.washington.edu/terms) · [Research paper](https://doi.org/10.1145/3290605.3300292)

## Photos and annotations

Jakob Stolberg (2022), *Image Dataset of Accessibility Barriers*, version 1, Zenodo. Data collection by Christopher Richters and Sami Nenno. Dataset distributed under CC BY 4.0. This package includes 144 resized JPEGs, converted YOLO annotations and annotated copies in an evaluation gallery. Source images and labels were selected from the published archive. All modifications were made for this experiment. [Dataset](https://doi.org/10.5281/zenodo.6382090) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Models

The included barriers.pt checkpoint was fine-tuned from Ultralytics YOLOv8n. Ultralytics publishes its software and pretrained models under its AGPL-3.0 offering with a separate enterprise licensing option. The vision source, training recipe, pilot data, split manifest and environment needed to reproduce this derivative are included. [Ultralytics licensing](https://www.ultralytics.com/license) · [Pretrained checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)

Optional text inference was tested with Qwen2.5-0.5B-Instruct Q4_K_M and llama.cpp b13007. Obtain these separately when enabling the local assistant. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · [llama.cpp](https://github.com/ggml-org/llama.cpp)

