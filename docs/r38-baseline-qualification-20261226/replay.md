# Costs, safety and replay of the R34v2 qualification

[Summary](../r38-r34v2-baseline-qualification-2026-12-26.md) · [Experiment definitions](experiments.md)

## What ran

One fictitious control and 72 paid document requests, all for `deepseek/deepseek-v4.1-flash-1214`. Full context means the 12 registered historical bills only. The reader received edited Paddle text, native region positions, page dimensions and task instructions. The short and long registration probes also supplied selected literal spans from that same OCR. No numerical evaluation output, private annotation source, original PDF, image, real validation document, Ext document or account credential was included in page content. Separate local analyses used frozen comparative aggregates and evaluation precedents. Those precedents are declared in the corresponding appendix. The AI reviewers do not constitute independent human validation.

I checked the live eligible endpoint metadata, then set `provider.zdr=true`, `data_collection=deny`, `require_parameters=true` and an FP8 allowlist of Doubleword, DeepInfra and Parasail. All receipts identify Doubleword or Parasail. See OpenRouter's [retention documentation](https://openrouter.ai/docs/guides/features/zdr) and [routing controls](https://openrouter.ai/docs/guides/routing/provider-selection). I relied on the previously confirmed project settings for optional input/output logging and discount participation. These are separate from the provider route and were not independently observable here. This is a record of requested controls and observed receipts, with no claim of independent inspection of provider storage.

The prompts requested `xhigh` reasoning with up to 65,536 completion tokens and a strict structured response. I required a stop, exact model, eligible provider, generation ID, prompt/completion counts, positive reasoning usage, parseable finite cost and response validation. I bound requests to panel, policy, task schema, exact input and outbound content hashes. A different call under the same logical index cannot be trusted as an old cached answer. No remote retry or secondary provider was invoked by the client on failure. All first attempts succeeded through this transport.

The private pilot ledger has a $1 limit. A pending attempt reserves $0.125829120 from the configured worst-case token price and allowance. It is settled from the receipt, rounding up to the next nanodollar. The largest completed call was $0.014320115. No bill incurred an unresolved or pending charge. Total **$0.292454471** from receipts. These are provider usage figures. The account balance may reflect unrelated activity.

| Job | Mean prompt | Mean completion | Mean reasoning within completion | Max completion | Dollars for 12 |
|---|---:|---:|---:|---:|---:|
| A direct | 18,679 | 11,077 | 9,751 | 20,864 | 0.04986 |
| B evidence | 14,962 | 34,682 | 29,011 | 46,291 | 0.13637 |
| C local binding | 2,086 | 1,834 | 1,571 | 5,770 | 0.00814 |
| D full binding | 6,439 | 2,484 | 2,192 | 4,478 | 0.01427 |
| E targeted | 7,861 | 3,816 | 3,459 | 7,718 | 0.01992 |
| F revised direct | 19,056 | 14,100 | 12,604 | 30,971 | 0.06278 |

## Cost interpretation

For an order-of-magnitude workload, use the actual joint job costs divided by 12, times the number of bills. The exercise deliberately overrepresents certain complications. Page length and provider routing can change. The pilot has 20/12 pages per bill versus 103/53 in the full direct subset. Very long responses may require grouping and a later document reconciliation. Treat these numbers as estimates for the specified tasks only.

* B + F + E on 53 would be about **$0.97**, including these 12. On the other 41 it would be about **$0.75** if the current evidence and prompts can be reused. For comparison, the initial A + B on all 53 projects to $0.82.
* C + D on one already nominated party-ID group per bill projects to **$0.37** for 200, or $0.35 on the other 188. This buys classification of nominations. It does not discover or certify every template slot. More groups, longer contexts and independent negative inventories cost extra.
* At the same per-group price, five groups per donor plus B + F + E on all 53 would cost roughly **$2.83**. Ten would cost **$4.70**. These are scenarios. The number of groups needed for complete template coverage is unmeasured. They exclude local labor, review, retries, other reader tasks and training. There is no authorization implied for a bulk run.

## Reproducing without another paid call

The aggregate report is in this repository. Private scripts, exact quotes and packet replays are kept separately at `~/.local/share/documentparsing/checkpoints/r38-baseline-qualification-20261226` on the working WSL environment. They contain confidential data, are restricted to the local account and must stay outside the codebase. This is a dated qualification harness with fixture-specific controls. It must not be used as an unattended production annotator.

From the project root on that workstation, verify the manifest first. The offline readback writes its own restricted scratch directory. Keep it private. Do not execute the archived dispatch entry points for replay.

```bash
base="$HOME/.local/share/documentparsing/checkpoints/r38-baseline-qualification-20261226"
(cd "$base" && sha256sum --quiet --check SHA256SUMS)
sha256sum --quiet --check "$base/source.sha256"
bash "$base/root/readback.sh"
```

The offline script uses the existing training environment, local tokenizer, frozen panel and real-train bytes. It does not run generation or use a key. The checkout base was `403d0ea2c017b55bdd118d467509cda725d53a3a` with concurrent local work. Actual file hashes take precedence over a branch name. Source hashes include the current checked-out validation, training and rendering components. A later source change should be handled as a new comparison. The raw OCR and full historical checkpoint trees are existing local dependencies.

| Private path | Verification |
|---|---|
| `root/qualification.sqlite` | 73 settled responses with request bindings, generation metadata, answer digest, billed amount and state. No chain-of-thought storage is needed. |
| `root/live.py`, `focus.py`, `resolve.py`, `revised.py` | Exact prompt, schema, envelope and route construction. The dispatch functions are historical test code. Offline replay reconstructs the request hashes only. |
| `root/audit.py`, `triage.py`, `bindcheck.py`, `outcomes.py` | Verify receipts and input digests, reconstruct B, anchor quotes, compare by identity, build twelve review packets and evaluate the separate service experiment. |
| `root/checksum.py` | Compare all 442 equipment occurrences and two omission inventories to the historical bank. |
| `root/fixture.py`, `through.py` | Two worked examples with 85 claimed leaves and 150 citations. Actual target and input round trips. |
| `reader`, `policy`, `parties`, `semantics` | Source-chain receipts, frozen references, controls and detailed post-read comparisons. See each appendix for methods. |
| `donors` and `newdonors` | Eight active and four privacy-only source tests, owner and physical controls. Run each `replay.sh` on a private scratch copy. |
| `fresh` | Fifty whole-shipment replays for the fifth pilot donor. Run `replay.sh` on a scratch copy next to the donor fixtures with `Z` unset. Includes the independent late-case comparison. |
| `placement` | Historical and schema-only workers, rebindings, printed geometry and CPU OCR. Use only the scripts in a fresh restricted directory for `run.sh`. Do not overwrite any frozen outputs. Browser, renderer and Paddle versions can affect new runs. |
| `decode` | Offline training-data preparation, scorer mutations and a page-cut stress test. See the [loader and scorer checks](decode.md). |

The archived offline readback passed and regenerated `checked.private`, `manual_queue.private` and `direct.private` byte for byte. The fresh replay reproduced the selected alternate, trial targets and final casing comparison on a new scratch copy. The native donor fixtures and recovered four bill bindings each reproduced their original output hashes. The Chrome and Paddle outputs are observations of the initial CPU run, without a claim of deterministic raster reproduction on other systems.

**Guard tests.** In scratch I injected wrong model, length finish, absent reasoning, unauthorized provider, invalid wire output, duplicate JSON key, malformed usage and invalid prices. Ten bad receipts failed the positive acceptance test. Five observation mutations and five changes to request configuration all invalidated their original binding. Seven bad pointers and nine malformed or colliding path controls failed. Forty reservation attempts across twelve workers under the pilot's maximum permitted only seven outstanding reservations, the correct number under the cap. A duplicate dispatch binding, over-reservation, invalid settlement, removal or revision of a settled row was rejected. These are local tests of this harness. Existing production readers and gates were left unchanged.
