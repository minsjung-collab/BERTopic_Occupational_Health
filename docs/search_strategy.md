# Search strategy and log

## Corpus retrieval (logged 1 August 2026)

NCBI Entrez Programming Utilities (Biopython), one query per journal:

```
"<ISSN>"[ISSN] AND ("2016"[PDAT] : "2025"[PDAT]) AND hasabstract[text] AND english[lang] NOT ( editorial[pt] OR comment[pt] OR letter[pt] OR news[pt] OR biography[pt] OR published erratum[pt] OR correction[pt] OR retraction[pt] OR "expression of concern"[pt] )
```

ISSNs: Occupational and Environmental Medicine 1351-0711; Scandinavian Journal of Work, Environment & Health 0355-3140; Journal of Occupational Health 1341-9145; Occupational Medicine 0962-7480.

The query returned 3202 records. Twelve Scandinavian Journal of Work, Environment & Health records published online in August–December 2025 but assigned to 2026 issues (volume 52) were excluded. No duplicate PMIDs or DOIs and no records under 30 words were found. Final corpus: 3190.

## Stepwise re-run (31 December 2026)

| Journal | Identified_ISSN_2016_2025 | With_abstract_English | After_publication_type_exclusion | Logged_retrieval_1Aug2026 | Excluded_issue_year_2026 | Final_corpus |
|---|---|---|---|---|---|---|
| OEM | 1303 | 1078 | 1077 | 1077 | 0 | 1077 |
| SJWEH | 713 | 613 | 608 | 608 | 12 | 596 |
| JOH | 775 | 711 | 710 | 710 | 0 | 710 |
| OM | 1187 | 808 | 806 | 807 | 0 | 807 |
| Total | 3978 | 3210 | 3201 | 3202 | 12 | 3190 |

"Identified" = journal and date only; "With abstract, English" adds hasabstract[text] AND english[lang]; "After publication-type exclusion" adds the NOT clause. The re-run found one record fewer in Occupational Medicine than the August log.

## Journal selectivity searches (Supplementary Table S15; run 31 December 2026)

For the four journals, each query was combined with `AND ("1351-0711"[ISSN] OR "0355-3140"[ISSN] OR "1341-9145"[ISSN] OR "0962-7480"[ISSN])`.

**Long working hours and cardiovascular outcomes** — PubMed 324; four journals 16 (4.9%)

```
("long working hours"[tiab] OR "long work hours"[tiab] OR "long hours"[tiab] OR overtime[tiab] OR overwork[tiab] OR karoshi[tiab] OR "extended working hours"[tiab]) AND (cardiovascular[tiab] OR coronary[tiab] OR "ischemic heart"[tiab] OR "ischaemic heart"[tiab] OR "heart disease"[tiab] OR myocardial[tiab] OR stroke[tiab] OR cerebrovascular[tiab]) AND hasabstract[text] AND english[lang] AND ("2016"[PDAT] : "2025"[PDAT])
```

**Psychosocial work factors and mental health** — PubMed 3481; four journals 106 (3.0%)

```
("job strain"[tiab] OR "effort-reward imbalance"[tiab] OR "job demands"[tiab] OR "psychosocial work"[tiab] OR "work stress"[tiab] OR "occupational stress"[tiab] OR "workplace bullying"[tiab]) AND (depression[tiab] OR depressive[tiab] OR anxiety[tiab] OR "mental health"[tiab] OR "mental disorder"[tiab] OR burnout[tiab]) AND hasabstract[text] AND english[lang] AND ("2016"[PDAT] : "2025"[PDAT])
```

**Occupational injuries** — PubMed 3495; four journals 145 (4.1%)

```
("Occupational Injuries"[MeSH] OR "Accidents, Occupational"[MeSH]) AND hasabstract[text] AND english[lang] AND ("2016"[PDAT] : "2025"[PDAT])
```

**Occupational exposure and cancer** — PubMed 1977; four journals 239 (12.1%)

```
"Occupational Exposure"[MeSH] AND "Neoplasms"[MeSH] AND hasabstract[text] AND english[lang] AND ("2016"[PDAT] : "2025"[PDAT])
```
