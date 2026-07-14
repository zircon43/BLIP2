# Reference material and provenance

No external repository is cloned or vendored as a dependency. The single official
implementation file is retained here for inspection; the pinned `transformers`
package supplies the executable model code.

- `modeling_blip_2_v4_46_3.py`: Hugging Face Transformers v4.46.3, original Apache-2.0
  copyright header retained. Source: https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/blip_2/modeling_blip_2.py
- `blip2_config.json`, checkpoint index, tensor headers, and image preprocessor:
  Salesforce/blip2-opt-2.7b revision `59a1ef6c1e5117b3f65523d1c6066825bcf315e3`.
  Checkpoint card: https://huggingface.co/Salesforce/blip2-opt-2.7b
- `dataset_info.json`: exact Hugging Face dataset revision and metadata.
  Source: https://huggingface.co/datasets/sayakpaul/coco-30-val-2014
- BLIP-2 paper: https://proceedings.mlr.press/v202/li23q.html

The image subset contains original COCO photographs. The image rights remain with
their respective owners; consult the source dataset and COCO terms before
redistribution. Raw images and model binaries are excluded from Git by default.

Local `data/raw/weights/manifest.json` records the original checkpoint URLs, byte
ranges, tensor names, and hashes. `data/raw/images/manifest.json` records exact
source rows, image metadata, revision, and image hashes.
