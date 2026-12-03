import unittest,tempfile,importlib.util
HAS_LXML=importlib.util.find_spec("lxml") is not None
from pathlib import Path
spec=importlib.util.spec_from_file_location("jicheng_parser",Path(__file__).parents[1]/"tools/prepare_jicheng.py")
if HAS_LXML:
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
@unittest.skipUnless(HAS_LXML,"Install the data extra to run classical HTML parser tests")
class ClassicalParserTests(unittest.TestCase):
 def parse(self,source):
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/"index.html";p.write_text(source,encoding="utf-8")
   return module.parse_book(p,"book","pinned-revision",max_chars=40)
 def test_explicit_composition_preserves_quantities(self):
  from lxml import html
  node=html.fragment_fromstring('<span class="h-formula"><p><b>\u6842\u679d\u6e6f\u65b9\uff1a</b></p><p>\u6842\u679d<small>\u4e09\u5169\uff0c\u53bb\u76ae</small>\u828d\u85e5<small>\u4e09\u5169</small></p><p>\u53f3\u4e8c\u5473\u3002</p></span>')
  row=module.formulas(node)[0]
  self.assertEqual(row["name"],"\u6842\u679d\u6e6f")
  self.assertEqual(row["ingredients"],["\u6842\u679d","\u828d\u85e5"])
  self.assertEqual(row["ingredient_details"][0]["quantity_original"],"\u4e09\u5169\uff0c\u53bb\u76ae")
 def test_standalone_formula_does_not_attach_to_previous_section(self):
  rows,report=self.parse('<h2>A</h2><p>clause A</p><h2>B</h2><span class="h-formula"><p><b>anonymous recipe</b></p><p>original composition</p></span>')
  self.assertEqual(len(rows),2);self.assertEqual(rows[0]["formula"],[])
  self.assertEqual(rows[1]["record_type"],"standalone_formula")
 def test_header_and_preface_are_excluded(self):
  rows,report=self.parse('<header><h1>title</h1><p>metadata</p></header><h2>\u5e8f</h2><p>preface</p><h2>chapter</h2><p id="1">actual text</p>')
  self.assertEqual([r["text"] for r in rows],["actual text"])
  self.assertEqual(rows[0]["clause_no"],"1")
 def test_formula_is_not_mixed_into_clause_text(self):
  rows,_=self.parse('<h2>chapter</h2><span data-sec="p"><p>clause text</p><span class="h-formula"><p>recipe title</p><p>recipe text</p></span></span>')
  self.assertEqual(rows[0]["text"],"clause text");self.assertEqual(len(rows[0]["formula"]),1)

 def test_anonymous_recipe_is_not_given_a_fabricated_formula_name(self):
  from lxml import html
  node=html.fragment_fromstring('<span class="h-formula"><p><b>\u53c8\u65b9\uff1a</b></p><p>original composition</p></span>')
  row=module.formulas(node)[0]
  self.assertIsNone(row["name"])
  self.assertEqual(row["title_original"],"\u53c8\u65b9\uff1a")
  self.assertIn("source_xpath",row)
