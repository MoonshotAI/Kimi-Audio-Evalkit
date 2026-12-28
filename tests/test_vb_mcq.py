import unittest

from almeval.datasets.ds_mqa import AudioMQADataset


class VoiceBenchChoiceTests(unittest.TestCase):
    def test_option_is_not_the_first_letter_of_an_explanation(self):
        dataset = AudioMQADataset.__new__(AudioMQADataset)
        for reply, expected in [
            ('The answer is clearly D.', 'D'),
            ('The answer is actually B.', 'B'),
            ('The answer is based on the audio: C.', 'C'),
            ('The answer is unclear.', None),
            ('The answer is A.', 'A'),
            ('答案是选项B。', 'B'),
            ('<1>**D)**', 'D'),
        ]:
            with self.subTest(reply=reply):
                self.assertEqual(dataset.extract_answer_vb_mcq(reply), expected)
