import torch
from safetensors.torch import save_file
from transformers import Blip2QFormerConfig, Blip2QFormerModel, Blip2VisionConfig, Blip2VisionModel

from bridgebench.frozen import encode, load_group


def test_meta_loading_preserves_official_model_outputs_and_freezes_parameters(tmp_path):
    torch.manual_seed(5)
    torch.set_num_threads(2)
    vc = Blip2VisionConfig(hidden_size=32, intermediate_size=48, num_attention_heads=4,
                          num_hidden_layers=2, image_size=28, patch_size=14)
    qc = Blip2QFormerConfig(hidden_size=24, intermediate_size=48, num_attention_heads=4,
                           encoder_hidden_size=32, num_hidden_layers=2)
    vision, qformer = Blip2VisionModel(vc).eval(), Blip2QFormerModel(qc).eval()
    query, pixels = torch.randn(1, 3, 24), torch.randn(2, 3, 28, 28)
    expected = encode(vision, qformer, query, pixels)
    with torch.device("meta"):
        v2, q2 = Blip2VisionModel(vc), Blip2QFormerModel(qc)
    for prefix, original, restored in [("vision_model", vision, v2), ("qformer", qformer, q2)]:
        file = tmp_path / f"{prefix}.safetensors"
        save_file({f"{prefix}.{k}": v for k, v in original.state_dict().items()}, str(file))
        load_group(restored, file, prefix, "cpu", torch.float32)
        assert not any(p.requires_grad for p in restored.parameters())
        assert not any(p.is_meta for p in restored.parameters())
        assert not restored.training
    torch.testing.assert_close(encode(v2, q2, query, pixels), expected, atol=0, rtol=0)
