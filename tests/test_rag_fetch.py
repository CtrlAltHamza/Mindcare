import copy
import json
from email.message import Message
import struct
from types import SimpleNamespace
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
import zlib

import pytest

from backend.modules.rag import rag_fetch


ARTICLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink">
  <front><journal-meta><journal-title>Open Research Journal</journal-title></journal-meta>
    <article-meta>
      <article-id pub-id-type="pmcid">PMC12345</article-id>
      <article-id pub-id-type="pmid">98765</article-id>
      <article-id pub-id-type="doi">10.1234/example.1</article-id>
      <title-group><article-title>Screening and psychological distress</article-title></title-group>
      <contrib-group><contrib contrib-type="author"><name><given-names>Ada</given-names><surname>Researcher</surname></name></contrib></contrib-group>
      <pub-date><year>2024</year></pub-date>
      <abstract><p>PHQ-9 scores were assessed; p &lt; 0.05.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec><title>Results</title><p>Participants completed the GAD-7 scale.</p></sec>
    <table-wrap id="t1">
      <label>Table 1</label>
      <caption><title>Screening scores</title><p>Scores by group.</p></caption>
      <table>
        <thead>
          <tr><th rowspan="2">Measure</th><th colspan="2">Participants</th></tr>
          <tr><th>Control</th><th>Intervention</th></tr>
        </thead>
        <tbody><tr><td>PHQ-9</td><td>12</td><td>8</td></tr></tbody>
      </table>
      <table-wrap-foot><fn><p>Values are mean scores.</p></fn></table-wrap-foot>
    </table-wrap>
    <fig id="f1">
      <label>Figure 1</label>
      <caption><title>Study flow</title><p>Participant enrollment by study stage.</p></caption>
      <graphic xlink:href="fig1.png"><alt-text>Flow diagram</alt-text></graphic>
    </fig>
  </body>
</article>
"""


def _png_bytes():
    def chunk(name, data):
        body = name + data
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + body + struct.pack(">I", crc)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


def test_default_keywords_and_credible_domain_enforcement():
    assert rag_fetch.DEFAULT_KEYWORDS == (
        "mental health screening",
        "major depressive disorder",
        "generalized anxiety disorder",
        "psychological distress assessment",
        "multimodal emotion recognition mental health",
    )
    assert rag_fetch.is_credible_url("https://europepmc.org/article/MED/123")
    assert rag_fetch.is_credible_url("https://pubmed.ncbi.nlm.nih.gov/123/")
    assert rag_fetch.is_credible_url("https://institution.edu/research")
    assert not rag_fetch.is_credible_url("https://mental-health-blog.example/articles")
    assert not rag_fetch.is_credible_url("http://europepmc.org/article/MED/123")
    assert not rag_fetch.is_credible_url("https://europepmc.org:8443/article/MED/123")

    called = []
    client = rag_fetch._HTTPClient(opener=lambda *args, **kwargs: called.append(args))
    with pytest.raises(ValueError, match="non-credible"):
        client.request("https://europepmc.org.attacker.example/article/123")
    assert called == []
    with pytest.raises(ValueError, match="non-credible"):
        rag_fetch._CredibleRedirectHandler().redirect_request(
            None, None, 302, "Found", {}, "https://attacker.example/redirected"
        )


def test_clean_text_repairs_garbage_without_changing_statistics_or_scales():
    value = rag_fetch.clean_text(
        "cafÃ©\ufffd\u200b p < 0.05; 95% CI 1.2\u20132.4; "
        "PHQ-9, GAD-7, PSS and follow-\nup"
    )
    assert "café" in value
    assert "\ufffd" not in value
    assert "\u200b" not in value
    assert "p < 0.05" in value
    assert "95% CI 1.2–2.4" in value
    assert "PHQ-9, GAD-7, PSS" in value
    assert "followup" in value
    assert rag_fetch.clean_text("PHQ-\n9") == "PHQ-9"
    assert rag_fetch.clean_text("ＡＢＣ") == "ABC"
    with pytest.raises(UnicodeDecodeError):
        rag_fetch.decode_utf8(b"\xff")
    declared = '<?xml version="1.0" encoding="iso-8859-1"?><p>café</p>'.encode("latin-1")
    assert "café" in rag_fetch.decode_utf8(declared)


def test_europe_pmc_search_is_open_access_and_sends_a_descriptive_user_agent():
    captured = {}

    class Response:
        headers = Message()

        def __init__(self):
            self.headers["Content-Type"] = "application/json; charset=utf-8"

        def read(self):
            return b'{"resultList":{"result":[{"pmcid":"PMC1"}]}}'

        def close(self):
            pass

    def opener(request, timeout):
        captured["url"] = request.full_url
        captured["user_agent"] = request.get_header("User-agent")
        captured["timeout"] = timeout
        return Response()

    client = rag_fetch.EuropePMCClient(opener=opener, sleep=lambda _delay: None)
    assert client.search("mental health screening", max_results=7) == [{"pmcid": "PMC1"}]
    query = parse_qs(urlsplit(captured["url"]).query)
    assert "OPEN_ACCESS:y" in query["query"][0]
    assert query["pageSize"] == ["7"]
    assert "MindCareBiomedicalRAG" in captured["user_agent"]
    assert captured["timeout"] > 0


def test_jats_table_extraction_preserves_spans_markdown_and_row_summaries():
    table = rag_fetch.extract_tables(ARTICLE_XML, source_format="xml")[0]
    assert table["label"] == "Table 1"
    assert table["title"] == "Screening scores"
    assert table["headers"] == ["Measure", "Participants / Control", "Participants / Intervention"]
    assert table["rows"] == [["PHQ-9", "12", "8"]]
    assert "| Measure | Participants / Control | Participants / Intervention |" in table["markdown"]
    assert "Values are mean scores." in table["markdown"]
    assert table["row_summaries"] == [
        "Measure: PHQ-9 | Participants / Control: 12 | Participants / Intervention: 8"
    ]


def test_jats_figures_and_optional_image_download_are_validated(tmp_path):
    figure = rag_fetch.extract_figures(
        ARTICLE_XML,
        base_url="https://europepmc.org/articles/PMC12345/bin/",
    )[0]
    assert figure["figure_id"] == "Figure 1"
    assert figure["title"] == "Study flow"
    assert "Participant enrollment" in figure["description"]
    assert figure["alt_text"] == "Flow diagram"
    assert figure["image_url"] == "https://europepmc.org/articles/PMC12345/bin/fig1.png"

    payload = _png_bytes()
    client = SimpleNamespace(request=lambda _url: SimpleNamespace(
        body=payload,
        headers={"Content-Type": "image/png", "Content-Length": str(len(payload))},
    ))
    destination = tmp_path / "figure.png"
    downloaded = rag_fetch.download_figure_image(
        figure["image_url"], destination, client=client, check_robots=False,
    )
    assert downloaded["sha256"]
    assert destination.read_bytes() == payload

    document = {"metadata": {"doc_id": "PMC12345"}, "figures": [copy.deepcopy(figure)]}
    rag_fetch._download_document_figures(
        document, tmp_path, client=client, check_robots=False,
    )
    assert document["metadata"]["figure_paths"] == [
        "figures/PMC12345/figure-1.png"
    ]
    rendered = rag_fetch.render_document_markdown(document, figure_path_prefix="../")
    assert "../figures/PMC12345/figure-1.png" in rendered

    invalid = SimpleNamespace(request=lambda _url: SimpleNamespace(
        body=b"not an image", headers={"Content-Type": "image/png"},
    ))
    assert rag_fetch.download_figure_image(
        figure["image_url"], tmp_path / "bad.png", client=invalid, check_robots=False,
    ) is None

    unavailable = SimpleNamespace(request=lambda _url: (_ for _ in ()).throw(URLError("offline")))
    optional = copy.deepcopy(figure)
    rag_fetch._download_document_figures(
        {"metadata": {"doc_id": "PMC12345"}, "figures": [optional]},
        tmp_path, client=unavailable, check_robots=False,
    )
    assert optional["local_path"] is None
    assert optional["description"]


def test_robots_denial_keeps_figure_description_without_fetching_image(monkeypatch, tmp_path):
    figure = {
        "figure_id": "Figure 1",
        "title": "Flow",
        "caption": "Study flow",
        "alt_text": "",
        "image_url": "https://europepmc.org/figure.png",
        "local_path": None,
        "description": "[Figure 1: Flow — Study flow]",
    }
    monkeypatch.setattr(rag_fetch, "_robots_allows", lambda *_args: False)
    document = {"metadata": {"doc_id": "PMC1"}, "figures": [figure]}
    rag_fetch._download_document_figures(document, tmp_path)
    assert figure["local_path"] is None
    assert figure["description"]


class FakeEuropePMC:
    def __init__(self):
        self.queries = []

    def search(self, keyword, max_results=25):
        self.queries.append((keyword, max_results))
        return [
            {
                "source": "PMC",
                "id": "12345",
                "pmcid": "PMC12345",
                "pmid": "98765",
                "doi": "10.1234/example.1",
                "isOpenAccess": "Y",
                "title": "Screening and psychological distress",
            },
            {
                "source": "PMC",
                "id": "12345",
                "pmcid": "PMC12345",
                "pmid": "98765",
                "doi": "10.1234/example.1",
                "isOpenAccess": "Y",
                "title": "Duplicate result",
            },
        ]

    def fetch_full_text(self, _record):
        return ARTICLE_XML


def test_split_and_combined_outputs_are_deduplicated_and_utf8(tmp_path):
    client = FakeEuropePMC()
    documents = rag_fetch.fetch_studies(
        keywords=["mental health screening"],
        max_results=5,
        europe_pmc_client=client,
        eutils_client=SimpleNamespace(search=lambda *args, **kwargs: pytest.fail("unexpected fallback")),
    )
    assert len(documents) == 1
    assert client.queries[0][0] == "mental health screening"
    document = documents[0]
    metadata = document["metadata"]
    assert {key for key in (
        "doc_id", "pmid", "pmcid", "doi", "title", "authors", "journal",
        "pub_year", "license", "source_name", "source_url", "credibility_tier", "fetched_at",
    )} <= metadata.keys()
    assert metadata["source_name"] == "Europe PMC"
    assert metadata["pmcid"] == "PMC12345"

    same_content = copy.deepcopy(document)
    same_content["metadata"]["doc_id"] = "different-id"
    same_content["metadata"]["pmcid"] = "PMC99999"
    same_content["metadata"]["doi"] = ""
    same_content["metadata"]["pmid"] = ""
    written = rag_fetch.save_studies([document, same_content], tmp_path, output_mode="both")
    assert written["documents"] == 1
    split_json = tmp_path / "studies" / "PMC12345.json"
    split_markdown = tmp_path / "studies" / "PMC12345.md"
    combined_jsonl = tmp_path / "combined_mental_health_studies.jsonl"
    combined_markdown = tmp_path / "combined_mental_health_studies.md"
    assert split_json.is_file() and split_markdown.is_file()
    assert split_json.read_bytes().decode("utf-8", errors="strict")
    assert "Figure Descriptions" in split_markdown.read_text(encoding="utf-8", errors="strict")
    rows = [json.loads(line) for line in combined_jsonl.read_text(encoding="utf-8", errors="strict").splitlines()]
    assert len(rows) == 1
    assert "Screening scores" in combined_markdown.read_text(encoding="utf-8", errors="strict")


def test_non_open_access_result_is_not_fetched():
    class ClosedAccessClient(FakeEuropePMC):
        def search(self, keyword, max_results=25):
            return [{"id": "1", "source": "PMC", "isOpenAccess": "N"}]

        def fetch_full_text(self, _record):
            pytest.fail("closed-access article must not be fetched")

    docs = rag_fetch.fetch_studies(
        keywords=["screening"],
        europe_pmc_client=ClosedAccessClient(),
        eutils_client=SimpleNamespace(search=lambda *args, **kwargs: []),
    )
    assert docs == []


def test_default_terms_and_ncbi_fallback_are_used_when_primary_has_no_results():
    class EmptyEuropePMC:
        def __init__(self):
            self.terms = []

        def search(self, keyword, max_results=25):
            self.terms.append(keyword)
            return []

    class FakeEUtils:
        def __init__(self):
            self.searched = []

        def search(self, keyword, max_results=25):
            self.searched.append(keyword)
            return [{"id": "12345"}]

        def fetch_full_text(self, _record):
            return ARTICLE_XML

    europe = EmptyEuropePMC()
    ncbi = FakeEUtils()
    documents = rag_fetch.fetch_studies(
        europe_pmc_client=europe,
        eutils_client=ncbi,
        max_results=1,
    )
    assert europe.terms == list(rag_fetch.DEFAULT_KEYWORDS)
    assert ncbi.searched == [rag_fetch.DEFAULT_KEYWORDS[0]]
    assert len(documents) == 1
    assert documents[0]["metadata"]["source_name"] == "NCBI PMC"
    assert documents[0]["metadata"]["pmcid"] == "PMC12345"
