from collections import UserDict
import unittest

from loop_spec.tokenization import encode_prompt, token_ids


class TokenizationTests(unittest.TestCase):
    def test_transformers_batch_encoding_and_legacy_lists_have_identical_ids(self):
        expected = [1, 4, 7]
        self.assertEqual(
            token_ids(UserDict(input_ids=expected, attention_mask=[1] * 3)), expected
        )
        self.assertEqual(token_ids(expected), expected)
        self.assertEqual(token_ids([expected]), expected)

    def test_template_requests_ids_and_handles_mapping_wrappers(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.kwargs = kwargs
                self.messages = messages
                return UserDict(input_ids=[1, 8, 9])

        tokenizer = Tokenizer()
        self.assertEqual(
            encode_prompt(tokenizer, {"prompt": "hello"}, vocab_size=10), [1, 8, 9]
        )
        self.assertFalse(tokenizer.kwargs["return_dict"])
        self.assertEqual(tokenizer.messages, [{"role": "user", "content": "hello"}])

    def test_raw_prompt_never_applies_chat_template(self):
        class Tokenizer:
            def encode(self, text, *, add_special_tokens):
                assert text == "raw code" and add_special_tokens
                return [1, 2]

        self.assertEqual(
            encode_prompt(Tokenizer(), {"format": "raw", "prompt": "raw code"}), [1, 2]
        )

    def test_invalid_ids_fail_before_reaching_vllm(self):
        for encoded in ["input_ids", ["input_ids"], [1.5], [True], [[1], [2]]]:
            with self.subTest(encoded=encoded), self.assertRaises(TypeError):
                token_ids(encoded)
        for encoded in [[], [-1], [10], {"attention_mask": [1]}]:
            with self.subTest(encoded=encoded), self.assertRaises(ValueError):
                token_ids(encoded, vocab_size=10)


if __name__ == "__main__":
    unittest.main()
