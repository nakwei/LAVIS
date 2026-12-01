import torch

from lavis.datasets.datasets.coco_vqa_datasets import COCOVQAInstructDataset


def test_okvqa_collater_preserves_one_target_per_image():
    dataset = COCOVQAInstructDataset(None, None, "", [])
    first_image = torch.zeros((3, 2, 2), device="cpu")
    second_image = torch.ones((3, 2, 2), device="cpu")
    samples = [
        {
            "image": first_image,
            "text_input": "What is in the first image?",
            "answers": ["dog", "puppy"],
            "weights": [0.75, 0.25],
            "text_output": "puppy",
        },
        {
            "image": second_image,
            "text_input": "What is in the second image?",
            "answers": ["cat", "kitten"],
            "weights": [0.5, 0.5],
            "text_output": "cat",
        },
    ]

    batch = dataset.collater(samples)

    assert batch["image"].shape[0] == 2
    assert torch.equal(batch["image"][0], first_image)
    assert torch.equal(batch["image"][1], second_image)
    assert batch["text_output"] == ["puppy", "cat"]
    assert batch["answer"] == ["dog", "puppy", "cat", "kitten"]
    assert batch["weight"] == [0.75, 0.25, 0.5, 0.5]
