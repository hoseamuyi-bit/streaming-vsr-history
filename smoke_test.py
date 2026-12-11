"""Exercise the released operators and verify the frozen checkpoint on CPU."""

import hashlib
import json

import torch

from streaming_vsr import DisplayResidual, WEIGHTS, back_project, current_features


def main():
    protocol = json.loads(WEIGHTS.with_name("protocol.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == protocol["weights"]

    torch.manual_seed(812301)
    decoded = torch.rand(1, 3, 16, 18)
    native = torch.rand(1, 3, 64, 72)
    with torch.inference_mode():
        head = DisplayResidual.pretrained()
        assert sum(p.numel() for p in head.parameters()) == 2435
        assert current_features(decoded, native).shape == (1, 28, 16, 18)
        projected = back_project(native, decoded)
        torch.testing.assert_close(projected, back_project(native, decoded, mode="adaptive"),
                                   rtol=0, atol=0)
        outputs = (projected, back_project(native, decoded, mode="adaptive", qp=19),
                   back_project(native, decoded, mode="zero"), head(decoded, native))
        for output in outputs:
            assert output.shape == native.shape
            assert torch.isfinite(output).all() and output.min() >= 0 and output.max() <= 1
            assert not torch.equal(output, native)
    print("Verified frozen checkpoint, display head, and all projection modes")


if __name__ == "__main__":
    main()

