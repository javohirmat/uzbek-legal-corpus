"""Offline checks. No inference server or vector store required."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from task_answers import (ATTACHED, evidence, requested_spelling, use_checked_task, InvalidAnswer, checked_format, complete, prepare,
                          validate, validate_record)


def completion(text, finish="stop"):
    choice = NS(finish_reason=finish, message=NS(content=text, reasoning="hidden"))
    return NS(choices=[choice], usage=NS(prompt_tokens=8, completion_tokens=5))


def schema():
    return {"type": "json_schema", "json_schema": {"name": "example", "schema": {
        "type": "object", "properties": {"count": {"type": "integer"}, "ready": {"type": "boolean"}},
        "required": ["count", "ready"], "additionalProperties": False}}}


class Tasks(unittest.TestCase):
    def test_report_routing(self):
        prompt = "Участок A-4. 12:00 насос P-5, 4,5 бар. Smena xulosasini yozing."
        self.assertTrue(use_checked_task(prompt, [], None, True, []))
        self.assertFalse(use_checked_task("JK 999-modda", [], None, True, [object()]))
        self.assertFalse(use_checked_task("Salom", [], None, False, []))

    def test_chunk_continuation_and_explicit_spelling(self):
        messages, _, _ = prepare("[A] 2.3 Архив хранится\n[B] 30 суток.\nBandni yozing.", [])
        self.assertIn("[2.3] Архив хранится 30 суток.", messages[-1]["content"])
        text = "Shahar uchun oʻquv yigʻilishi"
        self.assertEqual(requested_spelling(text, "Rasmiy xat"), text)
        self.assertEqual(requested_spelling(text, "oʻ oʻrniga õ, gʻ oʻrniga ğ, sh oʻrniga ş, ch oʻrniga ç"),
                         "Şahar uçun õquv yiğilişi")

    def test_timestamp_association(self):
        with self.assertRaises(InvalidAnswer):
            validate("08:00 5 bar 09:00 4 bar", "Smena xulosasi", "08:00 4 bar 09:00 5 bar", None)

    def test_source_line_is_copied_not_generated(self):
        q = "[A] 2.3 Архив хранится\n[B] 30 суток.\nBandni yozing."
        self.assertEqual(evidence(q, [], "[2.3] 30 kun."), [
            {"code": "document", "article": "2.3", "excerpt": "Архив хранится 30 суток."}])
        self.assertFalse(evidence(q, [], "[3.7] invented"))

    def test_explicit_field_names(self):
        prompt = "Faqat machine, count, ready maydonlarini yozing."
        with self.assertRaises(InvalidAnswer):
            validate('{"machine":"x","count":5,"tayyor":false}', prompt, prompt, {"type":"json_object"})

    def test_schema(self):
        fmt = checked_format(schema())
        validate_record('{"count":3,"ready":true}', fmt)
        for s in ['[]', '{"count":true,"ready":true}', '{"count":3,"ready":true,"id":5}',
                  '{"count":3}', '{"count":3,"count":4,"ready":true}', '{"count":NaN,"ready":true}']:
            with self.assertRaises(InvalidAnswer):
                validate_record(s, fmt)

    def test_bounded_schema(self):
        value = schema()
        value["json_schema"]["schema"]["properties"]["ready"] = {"$ref": "external"}
        with self.assertRaises(ValueError):
            checked_format(value)

    def test_source_and_ids(self):
        q = "Band raqamini yozing.\n" + ATTACHED + "\n3.1 Отчёт готов.\n3.2 Архив закрыт."
        messages, instruction, source = prepare(q, [])
        self.assertIn("[3.1] Отчёт", messages[-1]["content"])
        self.assertTrue(messages[-1]["content"].endswith("yozing.\n"))
        validate("[3.1] Hisobot tayyor.", instruction, source, None)
        validate("Hujjatda bu maʼlumot yoʻq", instruction, source, None)
        for bad in ["Hisobot tayyor", "[3.1]", "[4.7] Hisobot tayyor"]:
            with self.assertRaises(InvalidAnswer):
                validate(bad, instruction, source, None)

    def test_retry_and_usage(self):
        client = Mock()
        client.chat.completions.create.side_effect = [completion("bad"), completion('{"count":3,"ready":true}')]
        answer, usage = complete(client, "JSON", [], checked_format(schema()))
        self.assertIn("true", answer)
        self.assertEqual(usage["total_tokens"], 26)
        self.assertIs(client.chat.completions.create.call_args.kwargs["stream"], False)

    def test_no_reasoning_or_partial_answer(self):
        for result in [completion(""), completion(None), completion("half", "length"),
                       completion("<think>private"), completion("A repeated heading\n" * 8)]:
            client = Mock()
            client.chat.completions.create.return_value = result
            with self.assertRaises(InvalidAnswer):
                complete(client, "rasmiy xat", [])
            self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_script_and_letter(self):
        for answer, prompt in [("Hisobot", "Кирилл ёзувида ёзинг"),
                               ("Ответ", "lotin yozuvida yozing"),
                               ("Qisqa xat", "130 soʻzli rasmiy xat"),
                               ("2021 yil", "xizmat yozuvi")]:
            with self.assertRaises(InvalidAnswer):
                validate(answer, prompt, prompt, None)

    def test_numbers_and_units(self):
        q = "Smena xulosasi"
        source = "P-5 12:00 4,5 бар 27 °C"
        validate("P-5 12:00 4,5 bar 27 °C", q, source, None)
        for text in ["P-6 12:00 4,5 bar 27 °C", "P-5 12:00 4,5 borga 27 °C", "P-5 12:01 4,5 bar 27 °C"]:
            with self.assertRaises(InvalidAnswer):
                validate(text, q, source, None)


if __name__ == "__main__":
    unittest.main()
