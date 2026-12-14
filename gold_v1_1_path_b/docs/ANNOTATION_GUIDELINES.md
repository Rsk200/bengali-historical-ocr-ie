# Bengali Historical & Civic Information Extraction — Formal Gold Standard Annotation Guidelines (v1.1)

**Corpus:** 2026 NCTB Class 9–10 *Bangladesh and Global Studies* (*বাংলাদেশ ও বিশ্বপরিচয়*), 38 Core Prose Pages (300 DPI)  
**Splits:** Development Set (`ch01`: `p001`–`p011`, 11 pages) | Held-Out Test Set (`ch02`: `p014`–`p024`, `ch08`: `p098`–`p105`, `ch09`: `p107`–`p114`, 27 pages)  
**Excluded Pages:** 6 End-of-Chapter Exercise/MCQ Pages (`p012`, `p013`, `p025`, `p106`, `p115`, `p116`)  
**Methodological Reference:** Multi-stage independent human annotation and supervisor-level adjudication adapted from *Ali, Rabby et al. (EMNLP 2023 Industry Track)*.

---

## 1. Blind Human-First Provenance & Anti-Leakage Protocol

1. **Direct Image-to-Text Grounding:** Every `gold_text` record is transcribed directly from the 300-DPI textbook page scan (`data/raw_scans/{split}/{page_id}.png`), normalized strictly to Unicode NFC (`\u09df`, `\u09dc`, `\u09dd` canonicalized via `src/normalise.py`).
2. **Zero OCR or LLM Pre-Annotation:** Annotators never view, copy, or post-edit outputs from any evaluated OCR system (`gemini_raw`, `tesseract_raw`, `easyocr`, `surya`, `marker_ocr`, `qwen_vl`) or any downstream LLM extraction. Label Studio task specifications contain empty `predictions` arrays.
3. **Strict Character-Offset Invariant:** Every annotated entity record `(name, entity_type, char_start, char_end)` must satisfy exact Python slice identity against its page's `gold_text`:
   ```python
   assert gold_text[char_start:char_end] == name
   ```
4. **Dual Independent Passes Followed by Rule-Based Adjudication:** Two annotators (`Annotator 1` and `Annotator 2`) independently label entities, directed relations, and event frames on the identical Unicode-NFC `gold_text`. Disagreements are resolved strictly via Adjudication Rules `A1`–`A4` (Section 6), preserving both individual annotator files alongside the adjudicated canonical Gold file.

---

## 2. Entity Ontology Specification (6 Canonical Categories)

Every entity mention must correspond to an explicit, referential span in the page text. Pronouns (*তিনি*, *তারা*, *এটি*) and generic common nouns (*মানুষ*, *জনগণ*, *নেতা*, *দেশ*) are **excluded**.

| Entity Type | Definition & Scope | Inclusion Rules & Positive Examples | Exclusion Rules & Negative Examples |
| :--- | :--- | :--- | :--- |
| **`PERSON`** | Named historical, political, military, intellectual, or international individuals. | Include contiguous honorifics, military ranks, or academic titles attached directly to a proper name: `শেরে বাংলা এ. কে. ফজলুল হক`, `বঙ্গবন্ধু শেখ মুজিবুর রহমান`, `লেফটেন্যান্ট জেনারেল জগজিৎ সিং অরোরা`, `আব্রাহাম লিংকন`, `উইনস্টন চার্চিল` | Bare unnamed office titles (`প্রধানমন্ত্রী`, `রাষ্ট্রপতি`, `মহাসচিব`) or collective demographics (`বাঙালি জাতি`, `বুদ্ধিজীবী`) when no individual name is attached. |
| **`ORGANIZATION`** | Formal political parties, alliances, legislatures, military forces, educational institutions, state regimes, and international bodies. | Political bodies (`আওয়ামী লীগ`, `মুসলিম লীগ`, `যুক্তফ্রন্ট`), legislatures/commissions (`পাকিস্তান গণপরিষদ`, `নির্বাচন কমিশন`), armed forces (`মুক্তিবাহিনী`, `পাকিস্তানি হানাদার বাহিনী`), universities (`ঢাকা বিশ্ববিদ্যালয়`), international bodies (`জাতিসংঘ`, `ইউনেস্কো`, `লীগ অব নেশনস`), explicit named regimes (`মুজিবনগর সরকার`, `আইয়ুব সরকার`). | Bare office/role nouns (`প্রধানমন্ত্রী`, `মুখ্যমন্ত্রী`, `স্পিকার` — enforced by `DISALLOWED_BARE_ORGANIZATION_TITLES` in `src/schema.py`); purely geographic references (`পাকিস্তান` when denoting territory). |
| **`LOCATION`** | Sovereign states (in territorial/geopolitical sense), provinces, cities, districts, campuses/grounds, battlefields, and memorial sites. | Countries/regions (`বাংলাদেশ`, `ভারত`, `পূর্ব পাকিস্তান`, `পূর্ববাংলা`, `পশ্চিম পাকিস্তান`, `মার্কিন যুক্তরাষ্ট্র`), cities/venues (`ঢাকা`, `করাচি`, `তেহরানে`, `রেসকোর্স ময়দানে`, `সোহরাওয়ার্দী উদ্যান`, `রায়েরবাজার বধ্যভূমি`, `কালুরঘাট বেতার কেন্দ্র`). | Toponyms embedded inside a formal `ORGANIZATION` name (`ঢাকা` inside `ঢাকা বিশ্ববিদ্যালয়` is not tagged separately). |
| **`EVENT`** | Named historical movements, wars, uprisings, massacres, elections, conferences, speeches, and officially commemorated days. | Movements/wars (`ভাষা আন্দোলন`, `মুক্তিযুদ্ধ`, `অসহযোগ আন্দোলন`, `ঊনসত্তরের গণঅভ্যুত্থান`, `প্রথম বিশ্বযুদ্ধ`, `দ্বিতীয় বিশ্বযুদ্ধ`), military operations (`অপারেশন সার্চলাইট`), elections (`১৯৭০ সালের সাধারণ নির্বাচন`, `জাতীয় সংসদ নির্বাচন`), commemorations (`শহিদ বুদ্ধিজীবী দিবস`, `আন্তর্জাতিক মাতৃভাষা দিবস`). | Generic verbs (`বিতর্ক শুরু হয়`, `প্রতিবাদ করে`) lacking a named or historically individuated event noun phrase. |
| **`DATE/PERIOD`** | Explicit calendar dates, years, months, centuries, and bounded historical eras. | Full calendar dates (`১৯৪৭ সালের ১৪ই আগস্ট`, `১৯৭১ সালের ৭ই মার্চ`, `১৯২০ সালের ১০ জানুয়ারি`), years/ranges (`১৯৫৪ সালে`, `১৯১৪-১৯১৮`, `১৯৪৭-১৯৭০`), multi-year eras (`বিশ শতকে`). | Vague unanchored temporal adverbs (`শুরু থেকেই`, `পরবর্তীকালে`, `বর্তমানে`, `নয় মাস` without calendar anchor). |
| **`DOCUMENT/TREATY/LAW`** | Named constitutions, statutes, charters, political manifestos, treaties, official decrees, and registered historical works. | Political charters/treaties (`৮ দফা চুক্তি`, `২১ দফা কর্মসূচি`, `৬ দফা`, `ঐতিহাসিক আত্মসমর্পণ দলিল`, `স্বাধীনতার ঘোষণাপত্র`), laws/constitutions (`সংবিধান`, `১৪৪ ধারা`, `নির্বাচনি আচরণবিধি`, `জাতিসংঘ সনদ`), landmark cultural/archival works (`কবর`, `মেমোরি অব দ্য ওয়ার্ল্ড ইন্টারন্যাশনাল রেজিস্টার`). | Unspecified generic words (`আইন`, `চুক্তি`, `প্রস্তাব`) not referring to a specific named instrument. |

*(Note on Tabular Cells: On statistical comparison tables such as `p008`, pure numeric ratio cells are excluded from the 6-class narrative entity evaluation schema so entity metrics strictly reflect semantic named entities).*

---

## 3. Directed Relation Ontology (10 Canonical Predicates)

Relations are directed triples `(Head Entity, relation_type, Tail Entity)` grounded within a single sentence or contiguous multi-sentence discourse unit on the same page, accompanied by a mandatory verbatim `evidence_span`. Every triple must satisfy the strict domain and range constraints enforced in `src/schema.py`:

| Relation Predicate | Allowed `head_type` (Subject) | Allowed `tail_type` (Object) | Operational Definition & Textbook Example |
| :--- | :--- | :--- | :--- |
| **`participated_in`** | `PERSON`, `ORGANIZATION` | `EVENT` | Actor actively takes part in, initiates, or contests an event: `(আওয়ামী লীগ, participated_in, ১৯৭০ সালের সাধারণ নির্বাচন)` |
| **`led_by`** | `ORGANIZATION`, `EVENT` | `PERSON` | Organization or movement is headed/commanded by an individual: `(তমদ্দুন মজলিস, led_by, আবুল কাশেম)` |
| **`member_of`** | `PERSON` | `ORGANIZATION` | Individual holds formal membership or office within an organization: `(ধীরেন্দ্রনাথ দত্ত, member_of, পাকিস্তান গণপরিষদ)` |
| **`occurred_at`** | `EVENT` | `LOCATION` | Event takes place at a geographic venue/location: `(ঐতিহাসিক ভাষণ, occurred_at, রেসকোর্স ময়দানে)` |
| **`occurred_on`** | `EVENT`, `DOCUMENT/TREATY/LAW` | `DATE/PERIOD` | Event or formal instrument occurs/is adopted on a date: `(মুক্তিযুদ্ধ, occurred_on, ১৯৭১ সালে)` |
| **`caused`** | `EVENT`, `DOCUMENT/TREATY/LAW` | `EVENT` | Upstream event or decree directly triggers a downstream event: `(১৪৪ ধারা, caused, ভাষা আন্দোলন)` |
| **`resulted_in`** | `EVENT` | `EVENT`, `DOCUMENT/TREATY/LAW`, `ORGANIZATION` | Event produces an institutional outcome, treaty, or subsequent event: `(প্রথম বিশ্বযুদ্ধ, resulted_in, লীগ অব নেশনস)` |
| **`preceded`** | `EVENT` | `EVENT` | Explicit chronological ordering stated between two events: `(প্রথম বিশ্বযুদ্ধ, preceded, দ্বিতীয় বিশ্বযুদ্ধ)` |
| **`signed_issued`** | `PERSON`, `ORGANIZATION` | `DOCUMENT/TREATY/LAW` | Actor drafts, signs, proclaims, or promulgates a document/law/charter: `(খাজা নাজিমুদ্দীন, signed_issued, ৮ দফা চুক্তি)` |
| **`located_in`** | `LOCATION`, `ORGANIZATION` | `LOCATION` | Spatial containment or institutional headquarters location: `(রেসকোর্স ময়দানে, located_in, ঢাকার)` |

---

## 4. Historical Event Frame Specification

Each page's salient historical developments are structured as multi-slot `EventFrame` records containing:
- **`event_type`:** Controlled uppercase event descriptor (e.g., `PROTEST`, `SPEECH`, `DECLARATION`, `MILITARY_ATTACK`, `MASSACRE`, `SURRENDER`, `ELECTION`, `CONSTITUTION_ADOPTION`, `INTERNATIONAL_CONFERENCE`, `PEACEKEEPING`).
- **`trigger_name` (Atomic Anchor):** Minimal verbatim nominal or verbal phrase anchoring the event in `gold_text` (e.g., `ঐতিহাসিক ভাষণ`, `স্বাধীনতা ঘোষণা`, `জাতিসংঘ গঠন`).
- **Atomic Slots (`date`, `location`, `participants`):** Exact verbatim strings for temporal and spatial arguments, plus participant records `{name, entity_type ∈ {PERSON, ORGANIZATION}, role}`.
- **Descriptive Slots (`causes`, `consequences`):** Concise factual clauses grounded directly in the page prose (evaluated via token overlap $\text{IoU} \ge 0.5$).
- **`evidence_span`:** Mandatory verbatim supporting sentence(s) from `gold_text`.

---

## 5. Handling of Complex & Edge-Case Linguistic Phenomena

### 5.1 Ambiguous Cases (Metonymy, Bare Titles, and Event-vs-Document)
1. **Country/Place Name vs. Governing Regime (`LOCATION` vs. `ORGANIZATION`):**
   - Tag as **`LOCATION`** when the noun denotes territory, geography, or sovereignty locus:  
     *"১৯৪৭ সালের ১৪ই আগস্ট **পাকিস্তান** [`LOCATION`] এবং ১৫ই আগস্ট **ভারত** [`LOCATION`] স্বাধীনতা লাভ করে।"*
   - Tag as **`ORGANIZATION`** only when an explicit governmental/institutional head noun is present:  
     *"**পাকিস্তান সরকার** [`ORGANIZATION`] ১৪৪ ধারা জারি করে।"* / *"**মুজিবনগর সরকার** [`ORGANIZATION`] গঠন করা হয়।"*
2. **Bare Office Titles:**
   - Standalone role nouns (*প্রধানমন্ত্রী*, *রাষ্ট্রপতি*, *মুখ্যমন্ত্রী*, *মহাসচিব*) are **never** tagged as `ORGANIZATION` or `PERSON` on their own. When immediately preceding a proper name (*প্রেসিডেন্ট জেনারেল ইয়াহিয়া খান*, *মার্কিন প্রেসিডেন্ট রুজভেল্ট*), the title+name span is tagged as `PERSON` (excluding any country modifier if separable, or keeping military/office title + name).
3. **Movement/Election vs. Charter/Law (`EVENT` vs. `DOCUMENT/TREATY/LAW`):**
   - Collective actions, wars, elections, and protests are **`EVENT`** (*ভাষা আন্দোলন*, *১৯৭০ সালের সাধারণ নির্বাচন*).
   - Written texts, manifestos, decrees, and constitutions are **`DOCUMENT/TREATY/LAW`** (*৬ দফা কর্মসূচি*, *৮ দফা চুক্তি*, *সংবিধান*).

### 5.2 Overlapping and Nested Entities (Maximal-Span Principle)
We enforce a **Flat Maximal-Span Non-Nesting Rule** so character offsets remain strictly disjoint within `entities`:
1. **Honorifics & Ranks Attached to Persons:** Tag the single maximal contiguous `PERSON` span including honorific/military rank (`বঙ্গবন্ধু শেখ মুজিবুর রহমান`, `শেরে বাংলা এ. কে. ফজলুল হক`, `মেজর জিয়াউর রহমান`), without creating a nested sub-span.
2. **Toponyms Embedded Inside Organization Names:** Tag the maximal institutional span as `ORGANIZATION` (`ঢাকা বিশ্ববিদ্যালয়`, `পূর্ব পাকিস্তান আওয়ামী মুসলিম লীগ`, `মুজিবনগর সরকার`, `কালুরঘাট বেতার কেন্দ্র` [`LOCATION` facility]), without separately tagging the embedded prefix `ঢাকা` or `পূর্ব পাকিস্তান`. An embedded location is tagged as `LOCATION` only when it occurs independently elsewhere in the sentence.

### 5.3 Bangla Inflectional Variations (Two-Stage Grounding-vs-Normalization Rule)
Bangla is an agglutinative language in which case markers (`-কে`, `-র`, `-এর`, `-এ`, `-তে`, `-য়`, `-দের`) fuse orthographically onto proper nouns:
1. **Stage 1 — Annotation Time (Full Orthographic Word-Token Grounding):** Annotators select the **complete orthographic word token** bounded by whitespace/punctuation (e.g., `যুক্তফ্রন্টকে`, `মুসলিম লীগের`, `রেসকোর্স ময়দানে`, `১৯৪৭ সালের ১৪ই আগস্ট`). Attempting to slice mid-word before vowel signs (`ে`, `ের`) breaks Unicode grapheme clusters and risks stem-clipping errors (such as accidentally slicing `কৃষক শ্রমিক পার্টির` into invalid `কৃষক শ্রমিক পার্`). Separate postpositional words (`থেকে`, `হতে`, `কর্তৃক`, `জন্য`) are **excluded** from the entity span.
2. **Stage 2 — Evaluation & IAA Time (Deterministic Suffix Stripping):** `strip_bangla_suffixes_for_matching()` in `src/normalise.py` strips inflectional endings (`-দেরকে`, `-গুলোতে`, `-ের`, `-এর`, `-কে`, `-তে`, `-য়ে`, `-য়`, `-ে`, `-র`) subject to `min_stem_length >= 2` base Bangla characters, mapping `আওয়ামী লীগকে` and `আওয়ামী লীগ` to the identical canonical stem `আওয়ামী লীগ`.

### 5.4 Event Triggers vs. Event Evidence Spans
- **`trigger_name`** captures the **minimal event anchor** (`২–৬` words, e.g., `স্বাধীনতা ঘোষণা`, `জাতিসংঘ গঠন`) used for atomic event alignment across annotators and systems.
- **`evidence_span`** captures the **complete verbatim enclosing sentence (or two-sentence clause)** from `gold_text` that explicitly substantiates the event trigger together with its `date`, `location`, `participants`, `causes`, and `consequences`.

---

## 6. Adjudication Rules for Resolving Dual-Annotator Disagreements

When `Annotator 1` and `Annotator 2` differ during independent annotation, the adjudicator resolves conflicts deterministically via four rules:

- **Rule A1 (Maximal Contiguous Temporal Anchor):** When a year qualifier immediately precedes a day/month expression (`১৯৪৭ সালের ১৪ই আগস্ট` vs. `১৪ই আগস্ট`), adjudicate in favor of the complete self-contained historical date (`১৯৪৭ সালের ১৪ই আগস্ট`).
- **Rule A2 (Orthographic Word-Boundary Preservation):** When one annotator includes an agglutinated Bangla case suffix (`ঢাকা বিশ্ববিদ্যালয়ের`) and the other strips it (`ঢাকা বিশ্ববিদ্যালয়`), retain the full whitespace-delimited orthographic surface token if stripping would slice an internal vowel diacritic (`ে`), while recording both as equivalent under stem-normalized IAA and Tier 1 evaluation. Where the clean nominative form matches an exact substring without breaking a diacritic, verify `gold_text[char_start:char_end] == name`.
- **Rule A3 (Syntactic Head-Noun Typing for Nested Spans):** Resolve overlapping `LOCATION` vs. `ORGANIZATION` spans (`মুজিবনগর` vs. `মুজিবনগর সরকার`) by assigning the label governed by the syntactic head noun (`সরকার` $\rightarrow$ `ORGANIZATION`, maximal span `মুজিবনগর সরকার`).
- **Rule A4 (Ontology Domain/Range Predicate Enforcement):** Resolve relation predicate disagreements (e.g., `signed_issued` vs. `caused` between a `PERSON`/`ORGANIZATION` and a `DOCUMENT/TREATY/LAW` such as `৮ দফা চুক্তি` or `২১ দফা`) strictly via the Pydantic domain/range matrix in `src/schema.py` (`PERSON/ORG -> DOC` requires `signed_issued`; `caused` is restricted to `EVENT/DOC -> EVENT`).
