import tempfile,unittest
from pathlib import Path
from tcm_kgqa.real_demo import validate_config,sample_bio
from tcm_kgqa.providers import chat_provider,embedder_provider
from tcm_kgqa.ner import ner_provider
from tcm_kgqa.data import bio_records
class RealWorkflowTests(unittest.TestCase):
 def test_disabled_execution_is_rejected_before_loading_models(self):
  with self.assertRaises(ValueError):validate_config({})
 def test_unknown_backends_do_not_fall_back(self):
  for factory in (chat_provider,embedder_provider,ner_provider):
   with self.assertRaises(ValueError):factory({})
 def test_sampling_preserves_real_text_spans_and_is_reproducible(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);source=root/"source.txt";source.write_text("A\tB-CMM\nB\tI-CMM\n\nC\tB-TCMP\n\nD\tO\n",encoding="utf-8")
   a=sample_bio(source,root/"a.txt",2,42);b=sample_bio(source,root/"b.txt",2,42)
   self.assertEqual((root/"a.txt").read_bytes(),(root/"b.txt").read_bytes())
   self.assertEqual(list(bio_records(root/"a.txt")),a)
 def test_all_expected_data_sources_are_required(self):
  cfg={"allow_model_calls":True,"allow_database_calls":True,"ner":{"backend":"local"},"chat":{"backend":"local"},"embedding":{"backend":"local"},"data":{"ner_train":"/missing/file"}}
  with self.assertRaises(FileNotFoundError):validate_config(cfg)
