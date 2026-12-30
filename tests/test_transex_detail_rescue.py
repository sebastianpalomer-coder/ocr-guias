import ast
import re
import unittest
import collections
from pathlib import Path

# Aislamos funciones puras de OCR; no invoca Tesseract ni requiere FastAPI.
source = Path(__file__).resolve().parents[1] / "main.py"
tree = ast.parse(source.read_text())
funcs = []
take = False
for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        if node.name == "normalizar_medio_m3":
            take = True
        if node.name == "procesar_factura_pdf":
            break
        if take:
            funcs.append(node)
ns = {"re": re, "Counter": collections.Counter}
exec(compile(ast.Module(body=funcs, type_ignores=[]), str(source), "exec"), ns)
parse = ns["interpretar_productos_transex"]
rescue = ns["rescatar_detalle_transex_separadores"]

class TestDetailRescue(unittest.TestCase):
    base = "| 8281 | HORMIGON GR05-90%-40 C/08 M3 E 74.992 + 599.936"
    crop = "--- OCR RESCATE 1 ---\n8281 | HORMIGON GR05-90%-40 C/08 M3 | 74.992 j 599.936"
    def test_separator_and_math(self):
        result = parse(self.base, self.crop, 599936)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["codigo"], result[0]["cantidad"], result[0]["precio"], result[0]["total_calculado"]), ("8281", 8.0, 74992, 599936))
        self.assertTrue(result[0]["cantidad_forzada"])
        self.assertTrue(result[0]["total_coincide"])
    def test_different_code_not_corroborated(self):
        self.assertEqual(rescue(self.base, self.crop.replace("8281", "1111"), 599936), [])
    def test_inconsistent_neto(self):
        self.assertEqual(rescue(self.base, self.crop, 600000), [])
    def test_no_crop_confirmation(self):
        self.assertEqual(rescue(self.base, "", 599936), [])
    def test_multiple_products(self):
        self.assertEqual(rescue(self.base + "\nCAR-INCOMP CARGA INCOMPLETA", self.crop, 599936), [])
        self.assertEqual(rescue(self.base + "\n1111 | HORMIGON GR10-90%-40 C/08", self.crop, 599936), [])
    def test_legacy_sequence(self):
        text = "4112 HORMIGON GB30-909\nCAR-INCOMP CARGA INCOMPLETA 3,00 90.354 271.062\n3,00 18.398 55.194"
        rs = parse(text, "", 326256)
        self.assertEqual([x["codigo"] for x in rs], ["4112", "CAR-INCOMP"])
        self.assertEqual([x["total_calculado"] for x in rs], [271062, 55194])

if __name__ == "__main__":
    unittest.main()
