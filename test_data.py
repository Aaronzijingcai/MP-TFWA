import unittest
from pathlib import Path

import torch

from data import load_data, my_collate


class Tokenizer:
    def __init__(self, sep, mask, mask_id):
        self.sep_token = sep
        self.mask_token = mask
        self.mask_token_id = mask_id

    def __call__(self, rows, **kwargs):
        vocab = {self.sep_token: 2, self.mask_token: self.mask_token_id}
        ids = [torch.tensor([vocab.get(word, 10) for word in row]) for row in rows]
        return {"input_ids": torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)}


class PromptTests(unittest.TestCase):
    def test_model_tokens(self):
        for tokens in [("[SEP]", "[MASK]", 103), ("[SEP]", "[MASK]", 4),
                       ("</s>", "<mask>", 50264)]:
            with self.subTest(tokens=tokens):
                tokenizer = Tokenizer(*tokens)
                loaders = load_data("trec", Path(__file__).parent / "data", tokenizer,
                                    3, 3, 0, 0, "question")
                for loader in loaders:
                    mrc, _, _, prompt, index = next(iter(loader))
                    self.assertEqual(index[:, 0].tolist(), [0, 1, 2])
                    for inputs in (mrc, prompt):
                        self.assertTrue((inputs["input_ids"] == 2).any(dim=1).all())
                    self.assertTrue((prompt["input_ids"][tuple(index.T)] == tokens[2]).all())

    def test_missing_and_duplicate_masks(self):
        tokenizer = Tokenizer("[SEP]", "[MASK]", 103)
        batch = [(["a"], 0, ["a"], ["a"]), (["b"], 1, ["b"], ["[MASK]", "[MASK]"])]
        with self.assertRaisesRegex(ValueError, "one mask"):
            my_collate(batch, tokenizer)
