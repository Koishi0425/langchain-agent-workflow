from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from dataclasses import dataclass   
from datetime import datetime   
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from schema import (
    get_product_document_json_schema,
    make_empty_product_document,
    schema_prompt_contract,
    validate_product_document,
)


WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "output"


@dataclass(frozen=True)
class Segment:
    text: str
    kind: str
    paragraph_index: int | None = None
    table_index: int | None = None
    row_index: int | None = None
    column_index: int | None = None
    cells: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedDoc:
    path: Path
    segments: list[Segment]

    @property
    def all_text(self) -> str:
        return "\n".join(seg.text for seg in self.segments if seg.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract product document schema from a docx file.")
    parser.add_argument("docx", nargs="?", help="DOCX file path. Defaults to --raw-index in data/raw.")
    parser.add_argument("--raw-index", type=int, default=1, help="1-based index in data/raw when docx is omitted.")
    parser.add_argument("--list-raw", action="store_true", help="List available data/raw docx files and exit.")
    parser.add_argument("--method", choices=["rules", "llm"], default="rules", help="Extraction method.")
    parser.add_argument("--max-chars", type=int, default=60000, help="Max document text chars sent to LLM.")
    parser.add_argument("--max-output-tokens", type=int, default=4000, help="Max tokens requested from LLM.")
    parser.add_argument("--prompt-schema", choices=["compact", "full"], default="compact", help="Schema detail sent to LLM.")
    parser.add_argument("--output", help="Output JSON path. Defaults to data/output/<doc>.schema.json.")
    args = parser.parse_args()

    raw_files = _raw_files()
    if args.list_raw:
        for index, path in enumerate(raw_files, 1):
            print(f"{index}. {path}")
        return

    source = Path(args.docx) if args.docx else _raw_file(raw_files, args.raw_index)
    if not source.is_absolute():
        source = (PROJECT_ROOT / source).resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    parsed = parse_docx(source)
    try:
        data = (
            extract_schema_llm(
                parsed,
                max_chars=args.max_chars,
                max_output_tokens=args.max_output_tokens,
                prompt_schema=args.prompt_schema,
            )
            if args.method == "llm"
            else extract_schema(parsed)
        )
    except RuntimeError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    suffix = "llm.schema.json" if args.method == "llm" else "schema.json"
    output = Path(args.output) if args.output else DEFAULT_OUTPUT_DIR / f"{source.stem}.{suffix}"
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = _summary(data)
    print(json.dumps({"output": str(output), **summary}, ensure_ascii=False, indent=2))


def parse_docx(path: Path) -> ParsedDoc:
    with zipfile.ZipFile(path) as package:
        xml = package.read("word/document.xml")

    root = ET.fromstring(xml)
    body = root.find(f"{WORD_NS}body")
    if body is None:
        return ParsedDoc(path=path, segments=[])

    segments: list[Segment] = []
    paragraph_index = 0
    table_index = 0

    for child in list(body):
        if child.tag == f"{WORD_NS}p":
            text = _clean_text(_xml_text(child))
            if text:
                paragraph_index += 1
                segments.append(
                    Segment(text=text, kind="paragraph", paragraph_index=paragraph_index)
                )
        elif child.tag == f"{WORD_NS}tbl":
            table_index += 1
            for row_index, row in enumerate(child.findall(f"{WORD_NS}tr"), 1):
                cells = tuple(
                    _clean_text(_xml_text(cell))
                    for cell in row.findall(f"{WORD_NS}tc")
                )
                cells = tuple(cell for cell in cells if cell)
                text = " | ".join(cells)
                if text:
                    segments.append(
                        Segment(
                            text=text,
                            kind="table_row",
                            table_index=table_index,
                            row_index=row_index,
                            cells=cells,
                        )
                    )

    return ParsedDoc(path=path, segments=segments)


def extract_schema(parsed: ParsedDoc) -> dict[str, Any]:
    data = make_empty_product_document(generated_at=datetime.now().isoformat(timespec="seconds"))
    text = parsed.all_text

    data["document_info"] = _document_info(parsed, text)
    data["parties_and_application"] = _parties_and_application(parsed)
    data["base_package"] = _base_package(parsed)
    data["optional_packages"] = _optional_packages(parsed)
    data["fee_and_term_rules"] = _fee_and_term_rules(parsed, data["base_package"]["packages"])
    data["agreement_rules"] = _agreement_rules(parsed)
    data["application_materials"] = _application_materials(parsed)
    data["eligibility_and_constraints"] = _eligibility_and_constraints(parsed)
    data["supplemental_rules"] = _supplemental_rules(parsed)

    warnings = _schema_warnings(data)
    issues = validate_product_document(data)
    data["extraction_meta"] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(parsed.path),
        "source_file_hash": _sha256(parsed.path),
        "method": "stdlib_docx_rules_v1",
        "llm_self_check": {
            "used_llm": False,
            "note": "规则抽取首版，用于按 schema 快速查看文档结构化效果。",
        },
        "validation_issues": issues,
        "validation_issue_count": len(issues),
        "schema_warnings": warnings,
        "review_status": "draft",
    }
    return data


def extract_schema_llm(
    parsed: ParsedDoc,
    *,
    max_chars: int = 60000,
    max_output_tokens: int = 4000,
    prompt_schema: str = "compact",
) -> dict[str, Any]:
    raw_data, model_name, prompt_chars = _call_llm_for_schema(
        parsed,
        max_chars=max_chars,
        max_output_tokens=max_output_tokens,
        prompt_schema=prompt_schema,
    )
    data = _complete_product_document(raw_data, parsed)
    issues = validate_product_document(data)
    data["extraction_meta"] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(parsed.path),
        "source_file_hash": _sha256(parsed.path),
        "method": "llm_schema_extraction_v1",
        "llm_self_check": {
            "used_llm": True,
            "model": model_name,
            "prompt_chars": prompt_chars,
            "prompt_schema": prompt_schema,
            "max_output_tokens": max_output_tokens,
            "note": "大模型按 schema 直接抽取，程序仅做字段补齐、去除多余字段和结构校验。",
        },
        "validation_issues": issues,
        "validation_issue_count": len(issues),
        "schema_warnings": _schema_warnings(data),
        "review_status": "draft",
    }
    return data


def _call_llm_for_schema(
    parsed: ParsedDoc,
    *,
    max_chars: int,
    max_output_tokens: int,
    prompt_schema: str,
) -> tuple[dict[str, Any], str, int]:
    from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI
    from config.settings import LLM_MODEL, LLM_TIMEOUT, OPENAI_API_KEY, OPENAI_BASE_URL

    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is missing in .env")
    if not LLM_MODEL:
        raise RuntimeError("LLM_MODEL is missing in .env")

    document_text = _document_text_for_llm(parsed, max_chars=max_chars)
    schema_text = (
        json.dumps(get_product_document_json_schema(), ensure_ascii=False)
        if prompt_schema == "full"
        else _compact_schema_guide()
    )
    template_text = (
        f"空对象模板，仅用于理解字段结构，不要求完整照抄：\n{json.dumps(make_empty_product_document(), ensure_ascii=False)}"
        if prompt_schema == "full"
        else "输出应尽量短；空字段、空数组、source_location、confidence、extraction_meta 都可以省略，程序会补齐。"
    )
    prompt = f"""你是业务产品套餐文档结构化抽取专家。

目标：从下面 DOCX 文档文本中，抽取一个符合 product_document_extraction schema 的 JSON 对象。

要求：
1. 只输出 JSON，不要 Markdown，不要解释。
2. 只使用给定 schema 的顶层和字段名，不要增加 schema 外字段；为了节省输出，可以只输出识别到的字段，缺失字段程序会补齐。
3. 不确定的字符串填空字符串，数字填 null，布尔填 null 或 false/true，数组填 []，对象填 {{}}。
4. 不要逐字搬运全文；每类规则最多提取 2 条核心条目，基础套餐最多提取 3 条，保持有逻辑、简洁、可追溯。
5. 每个抽取对象都要尽量保留 source_evidence；source_location 可根据文本前的 [P段落] / [T表R行] 填 paragraph_index、table_index、row_index。
6. 基础套餐只放基础资费档位；增值服务、权益、可选产品放 optional_packages；办理材料放 application_materials；准入/排除/必须条件放 eligibility_and_constraints。
7. 优先输出：document_info、base_package.packages、optional_packages、fee_and_term_rules、application_materials、eligibility_and_constraints。申请字段和协议条款可以少量或省略。

schema 约束摘要：
{schema_prompt_contract()}

Schema 说明：
{schema_text}

{template_text}

文档路径：{parsed.path}
文档文本：
{document_text}
"""
    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL or None, timeout=LLM_TIMEOUT)
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "你只输出一个严格 JSON 对象，不能输出 Markdown 或解释文字。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=max_output_tokens,
        )
    except AuthenticationError as exc:
        raise RuntimeError("LLM authentication failed: .env 中的 OPENAI_API_KEY 被服务端判定无效。") from exc
    except APIConnectionError as exc:
        raise RuntimeError("LLM connection failed: 无法连接模型服务，请检查网络或 OPENAI_BASE_URL。") from exc
    except APIStatusError as exc:
        raise RuntimeError(f"LLM request failed: HTTP {exc.status_code} {exc.response.text}") from exc
    content = response.choices[0].message.content or ""
    return _parse_json_text(content), LLM_MODEL, len(prompt)


def _document_text_for_llm(parsed: ParsedDoc, *, max_chars: int) -> str:
    lines: list[str] = []
    for seg in parsed.segments:
        if seg.kind == "paragraph":
            label = f"[P{seg.paragraph_index}]"
        else:
            label = f"[T{seg.table_index}R{seg.row_index}]"
        lines.append(f"{label} {seg.text}")
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[TRUNCATED] 文档过长，后续内容已截断。"


def _parse_json_text(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM output must be a JSON object")
    return data


def _compact_schema_guide() -> str:
    return """顶层必须包含：
document_info, parties_and_application, base_package, optional_packages, fee_and_term_rules, agreement_rules, application_materials, eligibility_and_constraints, supplemental_rules, extraction_meta。

可精简输出这些业务字段，其他字段程序补齐：
- document_info: title, product_name, product_family, effective_from, carrier, region。
- base_package.packages: package_name, speed, upstream_speed, downstream_speed, price, billing_period, contract_period, has_voice, source_evidence。
- optional_packages: package_type, name, category, description, fee_summary, options, source_evidence。
- fee_and_term_rules: rule_type, name, description, amount, billing_period, contract_period, conditions, applies_to, source_evidence。
- application_materials: material_name, material_type, required, condition, seal_required, signature_required, notes, source_evidence。
- eligibility_and_constraints: constraint_type, name, description, condition, result, blocks_recommendation, source_evidence。
- parties_and_application.application_fields.required/optional: label, required, value_type, options, source_evidence。
不要输出长篇全文，source_evidence 每条控制在 80 字以内。"""


def _complete_product_document(raw_data: dict[str, Any], parsed: ParsedDoc) -> dict[str, Any]:
    schema = get_product_document_json_schema()
    defaults = make_empty_product_document()
    data = _coerce_to_schema(raw_data, schema, defaults)
    if not isinstance(data, dict):
        data = defaults

    info = data["document_info"]
    info["filename"] = info.get("filename") or parsed.path.name
    info["source_path"] = info.get("source_path") or str(parsed.path)
    info["source_file_type"] = info.get("source_file_type") or parsed.path.suffix.lstrip(".").lower()
    info["document_id"] = info.get("document_id") or _document_id(parsed.path.name, parsed.path)

    meta = data["extraction_meta"]
    meta["generated_at"] = meta.get("generated_at") or datetime.now().isoformat(timespec="seconds")
    meta["source_file"] = meta.get("source_file") or str(parsed.path)
    meta["source_file_hash"] = meta.get("source_file_hash") or _sha256(parsed.path)
    meta["method"] = meta.get("method") or "llm_schema_extraction_v1"
    meta["review_status"] = meta.get("review_status") or "draft"
    return data


def _coerce_to_schema(value: Any, schema: dict[str, Any], default: Any) -> Any:
    schema_type = schema.get("type")
    types = schema_type if isinstance(schema_type, list) else [schema_type] if schema_type else []

    if "object" in types:
        if not isinstance(value, dict):
            value = default if isinstance(default, dict) else {}
        if schema.get("additionalProperties") is True and not schema.get("properties"):
            return dict(value)
        result: dict[str, Any] = {}
        props = schema.get("properties", {})
        default_obj = default if isinstance(default, dict) else {}
        for key, child_schema in props.items():
            child_default = default_obj.get(key, _default_for_schema(child_schema))
            result[key] = _coerce_to_schema(value.get(key, child_default), child_schema, child_default)
        return result

    if "array" in types:
        if not isinstance(value, list):
            return default if isinstance(default, list) else []
        item_schema = schema.get("items", {})
        return [_coerce_to_schema(item, item_schema, _default_for_schema(item_schema)) for item in value]

    if value is None and "null" in types:
        return None
    if "string" in types:
        if value is None:
            return default if isinstance(default, str) else ""
        return str(value)
    if "number" in types:
        if isinstance(value, bool):
            return default if isinstance(default, (int, float)) and not isinstance(default, bool) else None
        if isinstance(value, (int, float)):
            return float(value) if isinstance(value, float) else value
        if isinstance(value, str):
            match = re.search(r"-?\d+(?:\.\d+)?", value)
            return float(match.group(0)) if match else None
        return None
    if "integer" in types:
        if isinstance(value, bool):
            return default if isinstance(default, int) and not isinstance(default, bool) else 0
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            return int(value)
        return default if isinstance(default, int) else 0
    if "boolean" in types:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "1", "是", "必填", "需要"}:
                return True
            if lowered in {"false", "no", "0", "否", "选填", "不需要"}:
                return False
        return default if isinstance(default, bool) else False
    if "null" in types:
        return None
    return value


def _default_for_schema(schema: dict[str, Any]) -> Any:
    schema_type = schema.get("type")
    types = schema_type if isinstance(schema_type, list) else [schema_type] if schema_type else []
    if "object" in types:
        if not schema.get("properties"):
            return {}
        return {key: _default_for_schema(child) for key, child in schema.get("properties", {}).items()}
    if "array" in types:
        return []
    if "string" in types:
        return ""
    if "number" in types:
        return None if "null" in types else 0
    if "integer" in types:
        return 0
    if "boolean" in types:
        return False
    return None


def _document_info(parsed: ParsedDoc, text: str) -> dict[str, Any]:
    title = _title(parsed)
    product_name = _product_name(parsed.path.name, title)
    family = _product_family(product_name, title)
    carrier = "电信" if "电信" in text or "电信" in parsed.path.name else ""
    region = "上海" if "上海" in text or "上海" in parsed.path.name else ""
    effective_from = _effective_from(parsed.path.name + "\n" + text)

    return {
        "document_id": _document_id(parsed.path.name, parsed.path),
        "document_type": "申请登记表" if "申请" in title or "申请" in parsed.path.name else "",
        "title": title,
        "product_name": product_name,
        "product_family": family,
        "carrier": carrier,
        "region": region,
        "version": _version(parsed.path.name, text),
        "effective_from": effective_from,
        "effective_to": _effective_to(text),
        "document_status": "active" if effective_from else "",
        "filename": parsed.path.name,
        "source_path": str(parsed.path),
        "source_file_type": parsed.path.suffix.lstrip(".").lower(),
    }


def _parties_and_application(parsed: ParsedDoc) -> dict[str, Any]:
    required: list[dict[str, Any]] = []
    optional: list[dict[str, Any]] = []
    seen: set[str] = set()

    required_labels = {
        "客户名称",
        "客户地址",
        "装机地址",
        "联系人",
        "联系电话",
        "经办人",
        "身份证",
        "证件号码",
        "统一社会信用代码",
        "营业执照",
        "签约期限",
        "申请日期",
        "套餐",
        "带宽",
    }

    for seg in parsed.segments:
        if seg.kind != "table_row":
            continue
        if _is_noise_table_row(seg):
            continue
        labels = _application_labels(seg)
        for label in labels:
            if len(label) > 28:
                continue
            key = _field_key(label)
            if key in seen:
                continue
            seen.add(key)
            target = required if _matches_any(label, required_labels) else optional
            target.append(
                _application_field(
                    label=label,
                    seg=seg,
                    required=target is required,
                    options=_checkbox_options(seg.text),
                    value_type=_value_type(label, seg.text),
                )
            )

    provider = _service_provider(parsed)
    return {
        "service_provider": provider,
        "customer": {
            "name": "",
            "filled_values": [],
            "is_blank_form": True,
        },
        "application_fields": {
            "required": required[:20],
            "optional": optional[:20],
        },
        "application_notes": _application_notes(parsed),
    }


def _base_package(parsed: ParsedDoc) -> dict[str, Any]:
    packages = _package_items(parsed)
    included_items = _included_items(parsed)
    service_attributes = _service_attributes(parsed)
    sla = _sla(parsed)
    return {
        "packages": packages,
        "included_items": included_items,
        "service_attributes": service_attributes,
        "sla": sla,
    }


def _optional_packages(parsed: ParsedDoc) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    option_keywords = (
        "可选包",
        "权益包",
        "增值",
        "云享",
        "云电脑",
        "WiFi",
        "wifi",
        "WIFI",
        "固话",
        "语音",
        "摄像",
        "安全",
        "组网",
        "IT服务",
    )
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg) or _is_base_package_segment(seg):
            continue
        if not _contains_any(seg.text, option_keywords):
            continue
        if _looks_like_material(seg.text):
            continue
        name = _optional_name(seg)
        if not name or _is_amount_only(name):
            continue
        candidates.append(
            _optional_package(
                name=name,
                category=_category_for_optional(seg.text),
                package_type=_optional_type(seg.text),
                description=seg.text,
                seg=seg,
                options=_checkbox_options(seg.text),
                fee_summary=_fee_summary(seg.text),
            )
        )
    return _dedupe(candidates, ("package_type", "name", "description"))[:12]


def _fee_and_term_rules(parsed: ParsedDoc, packages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []

    for package in packages:
        if package.get("price") is None:
            continue
        rules.append(
            _fee_rule(
                rule_type="monthly_fee",
                name=f"{package['package_name']} 月费",
                description=package["source_evidence"],
                amount=package["price"],
                billing_period=package.get("billing_period", ""),
                contract_period=package.get("contract_period", ""),
                applies_to=[package["package_name"]],
                conditions=package.get("applicable_conditions", []),
                seg_location=package["source_location"],
                evidence=package["source_evidence"],
                confidence=package["confidence"],
            )
        )

    fee_keywords = (
        "月费",
        "资费",
        "费用",
        "收费",
        "一次性",
        "安装",
        "调测",
        "施工",
        "协议期",
        "合约期",
        "有效期",
        "违约金",
        "赔偿",
        "退订",
        "拆机",
        "发票",
        "押金",
    )
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg) or _is_base_package_segment(seg):
            continue
        if not _contains_any(seg.text, fee_keywords):
            continue
        if _looks_like_material(seg.text):
            continue
        if len(seg.text) < 6:
            continue
        amount = _amount(seg.text)
        rules.append(
            _fee_rule(
                rule_type=_rule_type(seg.text),
                name=_fee_name(seg.text),
                description=seg.text,
                amount=amount,
                billing_period=_billing_period(seg.text),
                contract_period=_contract_period(seg.text),
                applies_to=_applies_to(seg.text),
                conditions=_conditions(seg.text),
                seg_location=_location(seg),
                evidence=seg.text,
                confidence=0.72,
            )
        )

    return _dedupe(rules, ("rule_type", "name", "description"))[:20]


def _agreement_rules(parsed: ParsedDoc) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    agreement_keywords = (
        "协议",
        "承诺",
        "违约",
        "责任",
        "不得",
        "不可",
        "禁止",
        "退订",
        "拆机",
        "变更",
        "注销",
        "转让",
        "终止",
        "赔偿",
        "免责",
        "甲方",
        "乙方",
        "服务",
    )
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg):
            continue
        if len(seg.text) < 12 or not _contains_any(seg.text, agreement_keywords):
            continue
        if not _strong_agreement_evidence(seg.text):
            continue
        if _looks_like_material(seg.text):
            continue
        if seg.text.count("|") > 6 and not _contains_any(seg.text, ("协议", "承诺", "违约")):
            continue
        rules.append(
            _agreement_rule(
                rule_type=_agreement_type(seg.text),
                title=_agreement_title(seg.text),
                description=seg.text,
                severity=_severity(seg.text),
                applies_to=_applies_to(seg.text),
                obligation_party=_obligation_party(seg.text),
                conditions=_conditions(seg.text),
                consequence=_consequence(seg.text),
                seg=seg,
            )
        )
    return _dedupe(rules, ("rule_type", "title", "description"))[:16]


def _application_materials(parsed: ParsedDoc) -> list[dict[str, Any]]:
    materials: list[dict[str, Any]] = []
    material_names = {
        "营业执照": "license",
        "统一社会信用代码": "license",
        "身份证": "id_card",
        "经办人身份证": "id_card",
        "授权委托书": "authorization",
        "委托书": "authorization",
        "申请表": "form",
        "登记表": "form",
        "担保书": "guarantee",
        "承诺书": "commitment",
        "合同": "contract",
        "协议": "contract",
        "拓扑图": "topology",
        "公章": "seal",
        "业务受理单": "form",
    }

    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg) or not _material_evidence(seg):
            continue
        for material_name, material_type in material_names.items():
            if material_name not in seg.text:
                continue
            materials.append(
                {
                    "material_name": material_name,
                    "material_type": material_type,
                    "required": not _contains_any(seg.text, ("可选", "如需", "必要时")),
                    "applies_to": _applies_to(seg.text),
                    "condition": _condition_text(seg.text),
                    "copies": _copies(seg.text),
                    "format": _material_format(seg.text),
                    "seal_required": "盖章" in seg.text or "公章" in seg.text,
                    "seal_type": _seal_type(seg.text),
                    "signature_required": "签字" in seg.text or "签名" in seg.text or "签署" in seg.text,
                    "signature_party": _signature_party(seg.text),
                    "date_required": "日期" in seg.text,
                    "template_required": "模板" in seg.text or "指定" in seg.text,
                    "template_document": "",
                    "notes": _short(seg.text, 180),
                    "source_evidence": _short(seg.text, 240),
                    "source_location": _location(seg),
                    "confidence": 0.78,
                }
            )

    return _dedupe(materials, ("material_name",))


def _eligibility_and_constraints(parsed: ParsedDoc) -> list[dict[str, Any]]:
    constraints: list[dict[str, Any]] = []
    keywords = (
        "适用",
        "仅限",
        "限",
        "不适用",
        "不允许",
        "不得",
        "不可",
        "必须",
        "须",
        "需",
        "要求",
        "条件",
        "客户",
        "新装",
        "存量",
        "异址",
        "实名",
        "黑名单",
    )
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg):
            continue
        if len(seg.text) < 8 or not _contains_any(seg.text, keywords):
            continue
        if not _strong_constraint_evidence(seg.text):
            continue
        if _looks_like_material(seg.text) and not _contains_any(seg.text, ("必须", "须", "需", "条件")):
            continue
        if seg.text.count("|") > 8 and not _contains_any(seg.text, ("适用", "条件", "仅限", "不可", "不得")):
            continue
        constraints.append(
            {
                "constraint_type": _constraint_type(seg.text),
                "name": _constraint_name(seg.text),
                "description": _short(seg.text, 240),
                "condition": _condition_text(seg.text),
                "result": _constraint_result(seg.text),
                "blocks_recommendation": _contains_any(seg.text, ("不适用", "不允许", "不得", "不可", "禁止", "黑名单")),
                "applies_to": _applies_to(seg.text),
                "rule_source": "document",
                "normalized_logic": _normalized_logic(seg.text),
                "related_materials": _related_materials(seg.text),
                "related_fee_rules": _related_fee_rules(seg.text),
                "valid_from": _effective_from(seg.text),
                "valid_to": _effective_to(seg.text),
                "source_evidence": _short(seg.text, 240),
                "source_location": _location(seg),
                "confidence": 0.7,
            }
        )
    return _dedupe(constraints, ("constraint_type", "name", "description"))[:12]


def _supplemental_rules(parsed: ParsedDoc) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg):
            continue
        if not _contains_any(seg.text, ("附件", "附录", "补充", "承诺书", "备案表", "SLA")):
            continue
        if len(seg.text) < 10:
            continue
        fields = [
            _application_field(
                label=label,
                seg=seg,
                required=True,
                options=_checkbox_options(seg.text),
                value_type=_value_type(label, seg.text),
                confidence=0.66,
            )
            for label in _application_labels(seg)[:12]
        ]
        rules.append(
            {
                "source_type": _supplemental_source_type(seg.text),
                "name": _supplemental_name(seg.text),
                "description": _short(seg.text, 240),
                "fields": fields,
                "required_fields": [field["label"] for field in fields if field["required"]],
                "columns": list(seg.cells) if seg.cells else [],
                "rules": [{"text": _short(seg.text, 200)}],
                "source_evidence": _short(seg.text, 240),
                "source_location": _location(seg),
                "confidence": 0.66,
            }
        )
    return _dedupe(rules, ("source_type", "name", "description"))[:5]


def _package_items(parsed: ParsedDoc) -> list[dict[str, Any]]:
    packages: list[dict[str, Any]] = []
    for seg in parsed.segments:
        if not _is_base_package_segment(seg):
            continue
        if not _looks_like_package_row(seg.text):
            continue
        cells = list(seg.cells)
        speeds = _speeds(seg.text)
        amounts = _amounts(seg.text)
        contract_period = _contract_period(seg.text)
        billing_period = _billing_period(seg.text) or "月"
        code = _package_code(seg.text)

        if len(speeds) >= 2 and len(amounts) >= 2:
            for index, speed in enumerate(speeds):
                amount = amounts[index] if index < len(amounts) else None
                name = _package_name(seg.text, speed)
                packages.append(
                    _package_item(
                        name=name,
                        code=code,
                        speed=speed,
                        price=amount,
                        billing_period=billing_period,
                        contract_period=contract_period,
                        conditions=_conditions(seg.text),
                        seg=seg,
                    )
                )
            continue

        if cells:
            header_like = any(_contains_any(cell, ("套餐", "产品", "带宽", "月费", "资费")) for cell in cells)
            if header_like and len(cells) >= 2:
                row_speed = speeds[0] if speeds else _first_match(seg.text, r"\d+\s*[MG]") or ""
                row_amount = amounts[0] if amounts else None
                if row_speed or row_amount is not None:
                    packages.append(
                        _package_item(
                            name=_package_name(seg.text, row_speed),
                            code=code,
                            speed=row_speed,
                            price=row_amount,
                            billing_period=billing_period,
                            contract_period=contract_period,
                            conditions=_conditions(seg.text),
                            seg=seg,
                        )
                    )
                continue

        if speeds or amounts:
            speed = speeds[0] if speeds else ""
            packages.append(
                _package_item(
                    name=_package_name(seg.text, speed),
                    code=code,
                    speed=speed,
                    price=amounts[0] if amounts else None,
                    billing_period=billing_period,
                    contract_period=contract_period,
                    conditions=_conditions(seg.text),
                    seg=seg,
                )
            )

    return _dedupe(packages, ("package_name", "speed", "price", "source_evidence"))[:16]


def _package_item(
    *,
    name: str,
    code: str,
    speed: str,
    price: float | None,
    billing_period: str,
    contract_period: str,
    conditions: list[str],
    seg: Segment,
) -> dict[str, Any]:
    downstream = speed
    upstream = _upstream_speed(seg.text, speed)
    return {
        "package_name": _short(name or "基础套餐", 80),
        "package_code": code,
        "speed": speed,
        "upstream_speed": upstream,
        "downstream_speed": downstream,
        "bandwidth_unit": _bandwidth_unit(speed),
        "has_voice": _has_voice(seg.text),
        "price": price,
        "currency": "CNY",
        "billing_period": billing_period,
        "contract_period": contract_period,
        "quantity_limit": _quantity_limit(seg.text),
        "applicable_conditions": conditions,
        "source_evidence": _short(seg.text, 240),
        "source_location": _location(seg),
        "confidence": 0.74,
    }


def _optional_package(
    *,
    name: str,
    category: str,
    package_type: str,
    description: str,
    fee_summary: str,
    options: list[str],
    seg: Segment,
) -> dict[str, Any]:
    return {
        "package_type": package_type,
        "name": _short(name, 80),
        "category": category,
        "description": _short(description, 240),
        "fee_summary": fee_summary,
        "price_items": _price_items(description),
        "options": options,
        "required_with": _required_with(description),
        "incompatible_with": _incompatible_with(description),
        "applicable_conditions": _conditions(description),
        "source_evidence": _short(description, 240),
        "source_location": _location(seg),
        "confidence": 0.7,
    }


def _fee_rule(
    *,
    rule_type: str,
    name: str,
    description: str,
    amount: float | None,
    billing_period: str,
    contract_period: str,
    conditions: list[str],
    applies_to: list[str],
    seg_location: dict[str, Any],
    evidence: str,
    confidence: float,
) -> dict[str, Any]:
    return {
        "rule_type": rule_type,
        "name": _short(name, 80),
        "description": _short(description, 240),
        "amount": amount,
        "currency": "CNY",
        "billing_period": billing_period,
        "contract_period": contract_period,
        "conditions": conditions,
        "applies_to": applies_to,
        "source_evidence": _short(evidence, 240),
        "source_location": seg_location,
        "confidence": confidence,
    }


def _agreement_rule(
    *,
    rule_type: str,
    title: str,
    description: str,
    severity: str,
    applies_to: list[str],
    obligation_party: str,
    conditions: list[str],
    consequence: str,
    seg: Segment,
) -> dict[str, Any]:
    return {
        "rule_type": rule_type,
        "title": _short(title, 80),
        "description": _short(description, 260),
        "severity": severity,
        "applies_to": applies_to,
        "obligation_party": obligation_party,
        "conditions": conditions,
        "consequence": consequence,
        "source_evidence": _short(description, 240),
        "source_location": _location(seg),
        "confidence": 0.7,
    }


def _application_field(
    *,
    label: str,
    seg: Segment,
    required: bool,
    options: list[str] | None = None,
    value_type: str = "text",
    value: str | int | float | bool | None = None,
    confidence: float = 0.72,
) -> dict[str, Any]:
    return {
        "label": label,
        "field_key": _field_key(label),
        "required": bool(required),
        "value": value,
        "options": options or [],
        "value_type": value_type,
        "source_evidence": _short(seg.text, 220),
        "source_location": _location(seg),
        "confidence": confidence,
    }


def _raw_files() -> list[Path]:
    return sorted(RAW_DIR.glob("*.docx"))


def _raw_file(files: list[Path], index: int) -> Path:
    if not files:
        raise FileNotFoundError(f"No docx files found in {RAW_DIR}")
    if index < 1 or index > len(files):
        raise IndexError(f"--raw-index must be between 1 and {len(files)}")
    return files[index - 1]


def _xml_text(element: ET.Element) -> str:
    parts: list[str] = []
    for node in element.iter():
        if node.tag == f"{WORD_NS}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{WORD_NS}tab":
            parts.append(" ")
        elif node.tag in {f"{WORD_NS}br", f"{WORD_NS}cr"}:
            parts.append(" ")
    return "".join(parts)


def _clean_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" |")


def _clean_name(text: str) -> str:
    text = re.sub(r"^[□☑√*·\-\d.、\s]+", "", text)
    text = re.sub(r"[:：].*$", "", text)
    return _clean_text(text)


def _title(parsed: ParsedDoc) -> str:
    for seg in parsed.segments[:12]:
        if "申请" in seg.text or "套餐" in seg.text or "专线" in seg.text:
            return _short(seg.text, 120)
    return parsed.path.stem


def _product_name(filename: str, title: str) -> str:
    text = f"{filename} {title}"
    quoted = re.findall(r"[“\"']([^”\"']+)[”\"']", text)
    if quoted:
        base = quoted[0]
        if "互联网专线" in text:
            return f"互联网专线之{base}"
        return base
    match = re.search(r"(\d+\s*M[^，,。]*?套餐)", text, re.I)
    if match:
        return _clean_text(match.group(1))
    if "小微精品" in text:
        match = re.search(r"(小微精品[^，,。]*?套餐(?:（[^）]+）)?)", text)
        if match:
            return _clean_text(match.group(1))
        return "小微精品业务套餐"
    match = re.search(r"([^\s【】]+套餐)", text)
    return _clean_text(match.group(1)) if match else Path(filename).stem


def _product_family(product_name: str, title: str) -> str:
    text = f"{product_name} {title}"
    for family in ("精品专线", "智能专线", "智云上海专线", "小微精品", "互联网专线"):
        if family in text:
            return family
    return ""


def _version(filename: str, text: str) -> str:
    code = _package_code(filename + " " + text)
    date = _effective_from(filename + "\n" + text)
    return " ".join(part for part in (code, date) if part)


def _effective_from(text: str) -> str:
    patterns = [
        r"(\d{4})[.年/-](\d{1,2})[.月/-](\d{1,2})\s*日?\s*起",
        r"【?(\d{4})(\d{2})(\d{2})\s*起?】?",
        r"(\d{4})[.年/-](\d{1,2})[.月/-](\d{1,2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            year, month, day = match.groups()
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    return ""


def _effective_to(text: str) -> str:
    patterns = [
        r"(?:至|到|截止|有效期至)\s*(\d{4})[.年/-](\d{1,2})[.月/-](\d{1,2})",
        r"(\d{4})[.年/-](\d{1,2})[.月/-](\d{1,2})\s*(?:止|结束)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            year, month, day = match.groups()
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    return ""


def _document_id(filename: str, path: Path) -> str:
    code = _package_code(filename)
    digest = _sha256(path)[:10]
    return f"{code}-{digest}" if code else digest


def _service_provider(parsed: ParsedDoc) -> dict[str, Any]:
    text = parsed.all_text
    provider_name = ""
    for seg in parsed.segments:
        if "中国电信" in seg.text:
            provider_name = "中国电信"
            break
        if "服务商" in seg.text or "乙方" in seg.text:
            provider_name = _short(seg.text, 60)
            break
    contacts = _dedupe_strings(re.findall(r"(?:\d{3,4}-)?\d{7,8}|1[3-9]\d{9}|10000", text))
    return {
        "name": provider_name,
        "carrier": "电信" if "电信" in text else "",
        "region": "上海" if "上海" in text else "",
        "contact_channels": contacts,
    }


def _application_labels(seg: Segment) -> list[str]:
    labels: list[str] = []
    cells = list(seg.cells)
    for cell in cells:
        pieces = re.split(r"[|/／,，；;]", cell)
        for piece in pieces:
            piece = _clean_text(piece)
            if not piece:
                continue
            if "□" in piece or "☑" in piece:
                continue
            if len(piece) <= 2 and piece not in {"姓名", "地址"}:
                continue
            if _looks_like_sentence(piece):
                continue
            if _contains_any(piece, ("元", "月费", "资费")) and re.search(r"\d", piece):
                continue
            label = re.sub(r"[:：].*$", "", piece)
            label = re.sub(r"[（）()].*$", "", label) if len(label) > 8 else label
            label = _clean_text(label)
            if 2 <= len(label) <= 28 and _looks_like_label(label):
                labels.append(label)
    return _dedupe_strings(labels)


def _looks_like_label(text: str) -> bool:
    keywords = (
        "客户",
        "名称",
        "地址",
        "联系人",
        "电话",
        "手机",
        "邮箱",
        "证件",
        "身份证",
        "营业执照",
        "代码",
        "期限",
        "日期",
        "经办",
        "套餐",
        "带宽",
        "账号",
        "开票",
        "付款",
        "盖章",
        "签字",
        "接口",
        "路由",
        "IP",
        "业务",
        "申请",
    )
    return _contains_any(text, keywords) and not re.fullmatch(r"[\d.]+", text)


def _looks_like_sentence(text: str) -> bool:
    return len(text) > 16 and _contains_any(text, ("，", "。", "；", "：", "如", "需", "须", "不得", "协议"))


def _matches_any(text: str, labels: set[str]) -> bool:
    return any(label in text for label in labels)


def _field_key(label: str) -> str:
    mapping = {
        "客户名称": "customer_name",
        "客户地址": "customer_address",
        "装机地址": "installation_address",
        "联系人": "contact_person",
        "联系电话": "contact_phone",
        "手机": "mobile_phone",
        "邮箱": "email",
        "经办人": "handler_name",
        "身份证": "id_card_number",
        "证件号码": "id_number",
        "统一社会信用代码": "unified_social_credit_code",
        "营业执照": "business_license",
        "签约期限": "contract_period",
        "申请日期": "application_date",
        "套餐": "package",
        "带宽": "bandwidth",
        "接口": "interface",
        "IP": "ip_address",
        "付款": "payment_method",
        "开票": "invoice",
    }
    for key, value in mapping.items():
        if key in label:
            return value
    normalized = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", label).strip("_").lower()
    return f"field_{hashlib.sha1(normalized.encode('utf-8')).hexdigest()[:10]}"


def _value_type(label: str, text: str) -> str:
    if "□" in text or "☑" in text or "选" in label:
        return "multi_select" if _contains_any(text, ("多选", "可多选")) else "single_select"
    if _contains_any(label, ("日期", "时间")):
        return "date"
    if _contains_any(label, ("电话", "手机", "号码")):
        return "phone"
    if "邮箱" in label or "email" in label.lower():
        return "email"
    if _contains_any(label, ("金额", "费用", "数量", "带宽")):
        return "number"
    return "text"


def _application_notes(parsed: ParsedDoc) -> list[str]:
    notes: list[str] = []
    for seg in parsed.segments:
        if _contains_any(seg.text, ("填写说明", "注意事项", "办理说明", "备注", "说明：", "注：")):
            notes.append(_short(seg.text, 220))
    return _dedupe_strings(notes)


def _is_form_field_row(seg: Segment) -> bool:
    if seg.kind != "table_row":
        return False
    text = seg.text
    cells = list(seg.cells)
    if not cells:
        return False
    field_markers = ("*客户", "客户名称", "联系人", "联系电话", "身份证号码", "安装地址", "申请日期", "经办人")
    if _contains_any(text, field_markers) and not _contains_any(text, ("元", "协议期", "违约", "承诺", "附件")):
        return True
    short_label_cells = 0
    for cell in cells:
        if len(cell) <= 14 and _looks_like_label(cell):
            short_label_cells += 1
    return short_label_cells >= max(2, len(cells) - 1) and not _amounts(text)


def _is_noise_table_row(seg: Segment) -> bool:
    if seg.kind != "table_row":
        return False
    if seg.cells and re.fullmatch(r"\d+", seg.cells[0]):
        return True
    if re.match(r"^\d+\s*\|", seg.text):
        return True
    if seg.table_index and seg.table_index > 1:
        keep_keywords = ("填写说明", "须附", "必填", "SLA", "赔付", "承诺书", "备案", "材料")
        return not _contains_any(seg.text, keep_keywords)
    return False


def _is_base_package_segment(seg: Segment) -> bool:
    if _is_noise_table_row(seg):
        return False
    first_cell = seg.cells[0] if seg.cells else ""
    if _contains_any(first_cell, ("基础套餐", "小微上线", "小微在线")) and _speeds(seg.text):
        return True
    return _is_base_package_evidence(seg.text)


def _is_base_package_evidence(text: str) -> bool:
    if not _contains_any(text, ("基础套餐", "套餐资费", "速率", "带宽", "月费", "年费")):
        return False
    if _contains_any(
        text,
        (
            "套餐内包含",
            "可选增值",
            "可选包",
            "权益",
            "云电脑",
            "员工居家",
            "安全大脑",
            "企业云盘",
            "本服务仅对基础套餐",
            "首月折算",
            "专享服务",
            "入云专线",
        ),
    ):
        return False
    return bool(_speeds(text) and _amounts(text))


def _optional_name(seg: Segment) -> str:
    cells = [cell for cell in seg.cells if cell]
    if len(cells) >= 2 and len(cells[1]) <= 80:
        return _clean_name(cells[1])
    if cells:
        first = _clean_name(cells[0])
        if first and not _contains_any(first, ("可选", "增值服务", "权益")):
            return _short(first, 80)
    options = _checkbox_options(seg.text)
    if options:
        return _short("、".join(options[:3]), 80)
    package_options = _package_options(seg.text)
    if package_options:
        return _short(package_options[0], 80)
    return _short(_clean_name(seg.text), 80)


def _strong_agreement_evidence(text: str) -> bool:
    strong = (
        "本规则",
        "本协议",
        "协议期",
        "承诺",
        "违约",
        "不得",
        "不可",
        "退订",
        "拆机",
        "终止",
        "赔偿",
        "责任",
        "补充协议",
        "签署",
    )
    return _contains_any(text, strong)


def _material_evidence(seg: Segment) -> bool:
    text = seg.text
    if seg.paragraph_index is not None and seg.paragraph_index <= 5:
        return False
    if not _looks_like_material(text):
        return False
    material_actions = (
        "材料",
        "复印件",
        "原件",
        "盖章",
        "签署",
        "签字",
        "提交",
        "提供",
        "组成部分",
        "补充协议",
        "需填写",
        "必须填写",
        "必须使用",
    )
    return _contains_any(text, material_actions)


def _strong_constraint_evidence(text: str) -> bool:
    strong = (
        "不适用",
        "不允许",
        "不得",
        "不可",
        "禁止",
        "必须",
        "须",
        "需",
        "仅限",
        "限",
        "条件",
        "不能",
        "黑名单",
    )
    return _contains_any(text, strong)


def _looks_like_package_row(text: str) -> bool:
    if _contains_any(text, ("套餐", "带宽", "专线", "月费", "月租费", "资费", "产品", "小微")) and (
        _speeds(text) or _amounts(text)
    ):
        return True
    return bool(re.search(r"\d+\s*[MG]\b.*\d+(?:\.\d+)?\s*元", text, re.I))


def _speeds(text: str) -> list[str]:
    values = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*([MG])(?:bps|BPS|b)?", text, re.I):
        number = match.group(1)
        unit = match.group(2).upper()
        values.append(f"{number}{unit}")
    return _dedupe_strings(values)


def _amounts(text: str) -> list[float]:
    values: list[float] = []
    for match in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:元|￥|RMB|人民币)", text, re.I):
        value = float(match.group(1))
        if value > 0:
            values.append(value)
    if not values:
        for match in re.finditer(r"(?:月费|资费|价格|费用)[:：]?\s*(\d+(?:\.\d+)?)", text):
            values.append(float(match.group(1)))
    return values


def _amount(text: str) -> float | None:
    values = _amounts(text)
    return values[0] if values else None


def _package_name(text: str, speed: str) -> str:
    for name in ("小微上线", "小微在线"):
        if name in text:
            return f"{name}套餐"
    for pattern in (
        r"([^\s|，,。；;]{2,40}?套餐)",
        r"([^\s|，,。；;]{2,40}?专线)",
        r"([^\s|，,。；;]{2,40}?产品)",
    ):
        match = re.search(pattern, text)
        if match:
            name = _clean_text(match.group(1))
            if speed and speed not in name:
                return f"{speed} {name}"
            return name
    return f"{speed} 基础套餐".strip()


def _package_code(text: str) -> str:
    match = re.search(r"\b(YX\d+[A-Za-z]?)\b", text, re.I)
    return match.group(1).upper() if match else ""


def _upstream_speed(text: str, speed: str) -> str:
    normalized_speed = speed.upper().replace(" ", "")
    for match in re.finditer(
        r"(\d+(?:\.\d+)?\s*[MG])\s*/\s*(\d+(?:\.\d+)?\s*[MG])",
        text,
        re.I,
    ):
        upstream = match.group(1).upper().replace(" ", "")
        downstream = match.group(2).upper().replace(" ", "")
        if downstream == normalized_speed:
            return upstream
    match = re.search(r"上行[:：]?\s*(\d+(?:\.\d+)?\s*[MG])", text, re.I)
    if match:
        return _clean_text(match.group(1).upper().replace(" ", ""))
    return ""


def _bandwidth_unit(speed: str) -> str:
    if "G" in speed.upper():
        return "G"
    if "M" in speed.upper():
        return "M"
    return ""


def _has_voice(text: str) -> bool | None:
    if "不带语音" in text or "无语音" in text:
        return False
    if "带语音" in text or "固话" in text or "语音" in text:
        return True
    return None


def _quantity_limit(text: str) -> str:
    match = re.search(r"(限[^\s|，,。；;]{1,24})", text)
    return match.group(1) if match else ""


def _included_items(parsed: ParsedDoc) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg):
            continue
        if not _contains_any(seg.text, ("包含", "含", "赠送", "内含", "权益", "设备")):
            continue
        if _looks_like_material(seg.text):
            continue
        items.append(
            {
                "name": _included_name(seg.text),
                "description": _short(seg.text, 200),
                "source_evidence": _short(seg.text, 200),
                "source_location": _location(seg),
            }
        )
    return _dedupe(items, ("name", "description"))[:10]


def _included_name(text: str) -> str:
    options = _checkbox_options(text)
    if options:
        return options[0]
    return _short(_clean_name(text), 60)


def _service_attributes(parsed: ParsedDoc) -> list[dict[str, Any]]:
    attrs: list[dict[str, Any]] = []
    for seg in parsed.segments:
        if _is_noise_table_row(seg) or _is_form_field_row(seg):
            continue
        for name, keywords in {
            "接口标准": ("接口", "RJ45", "光口", "电口"),
            "固定IP": ("固定IP", "IP地址", "公网IP"),
            "SLA": ("SLA", "服务等级", "保障"),
            "接入方式": ("接入", "FTTO", "PON", "专线"),
        }.items():
            if _contains_any(seg.text, keywords):
                attrs.append(
                    {
                        "name": name,
                        "value": _short(seg.text, 160),
                        "source_evidence": _short(seg.text, 200),
                        "source_location": _location(seg),
                    }
                )
    return _dedupe(attrs, ("name",))[:8]


def _sla(parsed: ParsedDoc) -> dict[str, Any]:
    for seg in parsed.segments:
        if _contains_any(seg.text, ("SLA", "服务等级", "保障", "赔付")):
            return {
                "description": _short(seg.text, 220),
                "source_evidence": _short(seg.text, 220),
                "source_location": _location(seg),
            }
    return {}


def _checkbox_options(text: str) -> list[str]:
    options: list[str] = []
    for match in re.finditer(r"[□☑√■]\s*([^□☑√■|，,；;。\n]+)", text):
        option = _clean_text(match.group(1))
        option = re.sub(r"[:：].*$", "", option)
        if 1 < len(option) <= 40:
            options.append(option)
    return _dedupe_strings(options)


def _package_options(text: str) -> list[str]:
    options = re.findall(r"([A-Za-z0-9\u4e00-\u9fff（）()]+(?:包|权益|服务|WiFi|wifi|WIFI|云电脑|固话))", text)
    return _dedupe_strings([_clean_text(item) for item in options if 2 <= len(item) <= 40])


def _category_for_optional(text: str) -> str:
    for category in ("免费可选包", "增值收费可选包", "权益包", "语音包", "云享WiFi", "云电脑"):
        if category in text:
            return category
    if "免费" in text:
        return "免费可选包"
    if "收费" in text or "元" in text:
        return "增值收费可选包"
    if "权益" in text:
        return "权益包"
    return ""


def _optional_type(text: str) -> str:
    if "收费" in text or ("元" in text and "免费" not in text):
        return "paid_optional_package"
    if "权益" in text:
        return "benefit_package"
    return "free_optional_package"


def _fee_summary(text: str) -> str:
    amount_text = re.findall(r"\d+(?:\.\d+)?\s*元(?:/[年月日])?", text)
    if amount_text:
        return "；".join(_dedupe_strings(amount_text))
    if "免费" in text:
        return "免费"
    return ""


def _price_items(text: str) -> list[dict[str, Any]]:
    items = []
    for amount in _amounts(text):
        items.append({"amount": amount, "currency": "CNY", "billing_period": _billing_period(text)})
    return items


def _required_with(text: str) -> list[str]:
    if "同时" in text or "需订购" in text or "必须订购" in text:
        return _conditions(text)
    return []


def _incompatible_with(text: str) -> list[str]:
    values = []
    for pattern in (r"不得与([^，,。；;]+)", r"不可与([^，,。；;]+)", r"不兼容([^，,。；;]+)"):
        values.extend(_clean_text(match) for match in re.findall(pattern, text))
    return _dedupe_strings(values)


def _rule_type(text: str) -> str:
    if _contains_any(text, ("安装", "调测", "施工", "一次性")):
        return "installation_fee"
    if _contains_any(text, ("协议期", "合约期", "有效期")):
        return "contract_period"
    if _contains_any(text, ("违约金", "赔偿")):
        return "penalty"
    if _contains_any(text, ("退订", "拆机", "注销")):
        return "termination_fee"
    if _contains_any(text, ("折扣", "优惠", "减免")):
        return "discount"
    if _contains_any(text, ("发票", "开票")):
        return "invoice"
    if _contains_any(text, ("押金", "保证金")):
        return "deposit"
    return "fee"


def _fee_name(text: str) -> str:
    for keyword in ("安装调测费", "一次性费用", "月费", "协议期", "违约金", "退订费用", "拆机费用", "发票", "押金"):
        if keyword in text:
            return keyword
    return _short(_clean_name(text), 60)


def _billing_period(text: str) -> str:
    if re.search(r"元\s*/?\s*月|月费|每月", text):
        return "月"
    if re.search(r"元\s*/?\s*年|年费|每年", text):
        return "年"
    if "一次性" in text:
        return "一次性"
    return ""


def _contract_period(text: str) -> str:
    match = re.search(r"(协议期|合约期|签约期|有效期|期限)[:：]?\s*(\d+\s*(?:个月|月|年))", text)
    if match:
        return _clean_text(match.group(2))
    match = re.search(r"(\d+\s*(?:个月|月|年))\s*(?:协议|合约|签约|有效期)", text)
    return _clean_text(match.group(1)) if match else ""


def _conditions(text: str) -> list[str]:
    conditions = []
    for pattern in (
        r"(?:如|若|当|在|仅限|限|适用|满足)([^，,。；;]{2,60})",
        r"(客户[^，,。；;]{2,60})",
        r"(新装[^，,。；;]{2,60})",
        r"(存量[^，,。；;]{2,60})",
    ):
        conditions.extend(_clean_text(item) for item in re.findall(pattern, text))
    return _dedupe_strings([_short(item, 80) for item in conditions if item])


def _applies_to(text: str) -> list[str]:
    values = []
    for keyword in ("上海公司", "外地公司", "新装", "存量客户", "企业客户", "客户", "甲方", "乙方", "专线", "套餐"):
        if keyword in text:
            values.append(keyword)
    return _dedupe_strings(values)


def _agreement_type(text: str) -> str:
    if _contains_any(text, ("退订", "拆机", "注销", "终止")):
        return "termination"
    if _contains_any(text, ("违约", "赔偿", "责任")):
        return "liability"
    if _contains_any(text, ("不得", "不可", "禁止", "限制")):
        return "restriction"
    if _contains_any(text, ("服务", "保障", "SLA", "售后")):
        return "after_sales"
    return "agreement"


def _agreement_title(text: str) -> str:
    for keyword in ("退订规则", "拆机规则", "违约责任", "客户承诺", "服务协议", "使用限制", "售后规则"):
        if keyword[:2] in text:
            return keyword
    return _short(_clean_name(text), 50)


def _severity(text: str) -> str:
    if _contains_any(text, ("违约", "赔偿", "不得", "禁止", "必须", "须")):
        return "high"
    if _contains_any(text, ("需", "应", "限制", "退订", "拆机")):
        return "medium"
    return "low"


def _obligation_party(text: str) -> str:
    if "甲方" in text and "乙方" in text:
        return "双方"
    if "甲方" in text or "客户" in text:
        return "客户"
    if "乙方" in text or "服务商" in text or "电信" in text:
        return "服务商"
    return ""


def _consequence(text: str) -> str:
    for pattern in (
        r"(?:否则|违约|违反)[^，,。；;]*[，,。；;]?([^。；;]{2,80})",
        r"(?:需|须|应)承担([^。；;]{2,80})",
    ):
        match = re.search(pattern, text)
        if match:
            return _short(_clean_text(match.group(1)), 100)
    if _contains_any(text, ("违约金", "赔偿")):
        return "可能产生违约金或赔偿责任"
    return ""


def _looks_like_material(text: str) -> bool:
    return _contains_any(
        text,
        (
            "营业执照",
            "身份证",
            "授权委托",
            "委托书",
            "材料",
            "复印件",
            "原件",
            "申请表",
            "登记表",
            "担保书",
            "承诺书",
            "合同",
            "协议书",
            "拓扑图",
            "公章",
            "盖章",
        ),
    )


def _condition_text(text: str) -> str:
    conditions = _conditions(text)
    return "；".join(conditions[:3])


def _copies(text: str) -> str:
    match = re.search(r"(\d+\s*份|一式\s*[一二三四五六七八九十\d]\s*份)", text)
    return _clean_text(match.group(1)) if match else ""


def _material_format(text: str) -> str:
    if "原件" in text:
        return "original"
    if "复印件" in text:
        return "copy"
    if "扫描" in text or "电子" in text:
        return "electronic"
    if "照片" in text:
        return "photo"
    return ""


def _seal_type(text: str) -> str:
    for seal in ("公章", "合同章", "骑缝章"):
        if seal in text:
            return seal
    if "盖章" in text:
        return "盖章"
    return ""


def _signature_party(text: str) -> str:
    for party in ("经办人", "法人", "客户负责人", "授权代表", "甲方", "乙方"):
        if party in text:
            return party
    return ""


def _constraint_type(text: str) -> str:
    if _contains_any(text, ("不适用", "不允许", "不得", "不可", "禁止", "黑名单")):
        return "exclusion"
    if _contains_any(text, ("必须", "须", "需", "要求")):
        return "required_condition"
    if _contains_any(text, ("合规", "实名", "证照")):
        return "compliance"
    return "eligibility"


def _constraint_name(text: str) -> str:
    for keyword in ("适用条件", "办理条件", "客户限制", "新装限制", "实名要求", "材料要求", "不适用条件"):
        if keyword[:2] in text:
            return keyword
    return _short(_clean_name(text), 60)


def _constraint_result(text: str) -> str:
    if _contains_any(text, ("不适用", "不允许", "不得", "不可", "禁止")):
        return "不满足时不推荐或不可办理"
    if _contains_any(text, ("必须", "须", "需")):
        return "满足要求后可办理"
    return ""


def _normalized_logic(text: str) -> dict[str, Any]:
    return {
        "operator": "contains_any",
        "keywords": [keyword for keyword in ("新装", "存量", "上海", "企业", "实名", "黑名单") if keyword in text],
    }


def _related_materials(text: str) -> list[str]:
    names = []
    for name in ("营业执照", "身份证", "授权委托书", "申请表", "担保书", "承诺书", "合同", "拓扑图"):
        if name in text:
            names.append(name)
    return names


def _related_fee_rules(text: str) -> list[str]:
    names = []
    for name in ("安装费", "调测费", "月费", "违约金", "押金", "一次性费用"):
        if name in text:
            names.append(name)
    return names


def _supplemental_source_type(text: str) -> str:
    for source_type in ("附件", "附录", "承诺书", "备案表", "SLA附页"):
        if source_type.replace("附页", "") in text:
            return source_type
    return "补充说明"


def _supplemental_name(text: str) -> str:
    match = re.search(r"((?:附件|附录|承诺书|备案表|SLA)[^，,。；;|]{0,40})", text)
    return _clean_text(match.group(1)) if match else _short(_clean_name(text), 60)


def _schema_warnings(data: dict[str, Any]) -> list[str]:
    warnings = []
    if not data["base_package"]["packages"]:
        warnings.append("未识别到基础套餐档位，可能需要针对该版式补充解析规则。")
    if not data["fee_and_term_rules"]:
        warnings.append("未识别到费用与期限规则。")
    if not data["application_materials"]:
        warnings.append("未识别到办理材料。")
    return warnings


def _location(seg: Segment) -> dict[str, Any]:
    return {
        "page": None,
        "paragraph_index": seg.paragraph_index,
        "table_index": seg.table_index,
        "row_index": seg.row_index,
        "column_index": seg.column_index,
        "sheet_name": "",
        "path": "",
    }


def _short(text: str, limit: int) -> str:
    text = _clean_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _contains_any(text: str, keywords: tuple[str, ...] | list[str] | set[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _first_match(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text, re.I)
    return match.group(0) if match else None


def _is_amount_only(text: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:\.\d+)?\s*元?", text))


def _dedupe(items: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    seen = set()
    result = []
    for item in items:
        marker = tuple(json.dumps(item.get(key), ensure_ascii=False, sort_keys=True) for key in keys)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(item)
    return result


def _dedupe_strings(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        value = _clean_text(str(item))
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(data: dict[str, Any]) -> dict[str, int]:
    return {
        "base_packages": len(data["base_package"]["packages"]),
        "optional_packages": len(data["optional_packages"]),
        "fee_rules": len(data["fee_and_term_rules"]),
        "agreement_rules": len(data["agreement_rules"]),
        "materials": len(data["application_materials"]),
        "constraints": len(data["eligibility_and_constraints"]),
        "supplemental_rules": len(data["supplemental_rules"]),
        "validation_issue_count": data["extraction_meta"]["validation_issue_count"],
        "schema_warning_count": len(data["extraction_meta"]["schema_warnings"]),
    }


if __name__ == "__main__":
    main()
