# Ablazione pre-registrata su GDPa1

Protocollo congelato **v3.2**, SHA-256
`2c30d8dd43e20e01365f2e1075a2f664c3d965bd54c3c75a8470cc39e2707b9f`, congelato il
2026-12-15 prima di qualunque esecuzione.
→ [`PROTOCOL_ablation_v3.2_FROZEN.md`](PROTOCOL_ablation_v3.2_FROZEN.md)
e [`ADDENDUM_01_isotype_in_body.md`](ADDENDUM_01_isotype_in_body.md).

Il protocollo è passato attraverso quattro revisioni esterne prima del congelamento.
Correzioni accolte e applicate: margine di equivalenza 0.10 → 0.03, Holm al posto di
Benjamini-Hochberg, molteplicità dichiarata attraverso i contrasti, regola di arresto
della permutazione resa quantitativa, saggi idonei 10 → 11.

## Disegno

Fattoriale 2×4×2 su **15 celle** (`b0_esm0` è vuota e resta esclusa), sulla colonna
di fold ufficiale `hierarchical_cluster_IgG_isotype_stratified_fold`. Famiglia
confermatoria C1–C4, tutto il resto esplorativo. Tre bootstrap come comparatori:
B-primary su 197 cluster ricostruiti a soglia di identità 0.15, B-narrow sui 246
anticorpi, B-wide sui 5 fold. Correzione di **Holm su m = 8** — quattro test di
superiorità e quattro TOST di equivalenza.

Costo complessivo: **19 h 41 min** di calcolo su CPU. Notebook:
[`../notebooks/AdSentinel_ablation_full_GDPa1.ipynb`](../notebooks/AdSentinel_ablation_full_GDPa1.ipynb).

## Risultati confermatori

| Contrasto | Δρ | IC 95% | SE | MDE | p Holm | esito |
|---|---|---|---|---|---|---|
| C1 Pinze/thermal | +0.0275 | [-0.0021, +0.0583] | 0.0155 | 0.0433 | 0.4410 | **INCONCLUSIVE** |
| C2 Pinze@esm50/Tm1 | +0.0616 | [-0.0089, +0.1378] | 0.0371 | 0.1039 | 0.4470 | **INCONCLUSIVE** |
| C3 Body/global | +0.1664 | [+0.1264, +0.2056] | 0.0202 | 0.0565 | 0.0008 | **SUPPORTS** |
| C4 selectivity | +0.0337 | [-0.0022, +0.0710] | 0.0189 | 0.0528 | 0.4410 | **INCONCLUSIVE** |

**Il blocco Body aggiunge informazione.** Δρ = +0.1664 [+0.1264, +0.2056], p corretto
per Holm = 0.0008, cioè 62 volte sotto α = 0.05. È il risultato principale e sopravvive
alla correzione per molteplicità.

**Che cosa misura C3, detto con precisione.** È l'**effetto principale di Body ON contro
OFF, messo in pool sugli undici saggi idonei** e sulle celle appaiate del fattoriale,
come il protocollo congelato definisce l'Endpoint G. **Non** è l'incremento del Body
specificamente sopra ESM-2 completo a 1280 dimensioni, che è una domanda più fine e
separata. Il disegno produce anche la scomposizione per livello di ESM come risultato
esplorativo, e questo repository non la riporta, perché non fu scritta su un file di
risultati e quindi non è verificabile da quanto è pubblicato qui.

**I tre contrasti sulle Pinze sono inconclusivi, non negativi.** Tutti e tre cadono
sotto il proprio MDE (rapporti 0.64, 0.59, 0.64) e la potenza realizzata è ~43%, 38%,
43%: un lancio di moneta, non un'impossibilità. Per renderli decidibili servirebbero
**circa 603–666 anticorpi**, cioè 2,5–2,8 volte GDPa1. L'equivalenza non è dimostrata
per nessuno: tutti i TOST danno p = 1.0.

**Click non mostra alcun vantaggio medio.** Click4 − configurazione fissa = −0.0003;
Click15 − fissa = −0.0079; Click15 − Click4 = −0.0077. Nessuna stima è distinguibile
da zero. Separatamente, la selezione per fold e quella per voto di maggioranza
concordano nel 78,5% dei casi su 4 configurazioni e nel **46,2%** su 15, con 0 run
unanimi su 130: il percorso di cross-validation e quello di predizione userebbero
configurazioni diverse in una frazione sostanziale dei casi.

## Diagnostica di permutazione

600 permutazioni con derangement a livello di cluster, su Tm1, HIC e AC-SINS pH 6.0.
Tutte e tre **pulite**: Tm1 media +0.00042 (p 0.938), HIC +0.00552 (p 0.304),
AC-SINS pH 6.0 −0.00806 (p 0.077). Nessun leakage rilevato.

## Decomposizione del Body (esplorativa)

Quanto del vantaggio del Body è isotipo e quanto è fisica. 2000 ricampionamenti
B-primary. **Post-hoc: non fa parte della famiglia confermatoria.**

| Saggio | solo isotipo | solo fis.-chim. | Body intero | residuo | IC 95% residuo | esclude 0 |
|---|---|---|---|---|---|---|
| HIC | +0.040 | +0.187 | +0.257 | +0.217 | [+0.087, +0.341] | **sì** |
| HAC | +0.117 | +0.049 | +0.192 | +0.074 | [-0.044, +0.202] | no |
| PR_CHO | -0.187 | -0.267 | -0.163 | +0.025 | [-0.088, +0.126] | no |
| PR_Ova | -0.110 | -0.114 | -0.029 | +0.081 | [-0.029, +0.184] | no |
| SEC %Monomer | +0.405 | +0.036 | +0.429 | +0.024 | [-0.032, +0.080] | no |
| SMAC | +0.026 | +0.228 | +0.239 | +0.213 | [+0.076, +0.339] | **sì** |
| AC-SINS_pH6.0 | +0.189 | -0.169 | +0.135 | -0.054 | [-0.125, +0.012] | no |
| AC-SINS_pH7.4 | -0.019 | -0.061 | -0.005 | +0.014 | [-0.089, +0.114] | no |
| Tonset | +0.389 | +0.026 | +0.392 | +0.002 | [-0.087, +0.082] | no |
| Tm1 | +0.259 | -0.118 | +0.259 | +0.000 | [-0.063, +0.063] | no |
| Tm2 | +0.181 | -0.096 | +0.264 | +0.083 | [-0.006, +0.182] | no |
| Purity | -0.029 | -0.105 | -0.047 | -0.018 | [-0.119, +0.088] | no |
| Titer | -0.088 | +0.006 | +0.059 | +0.147 | [+0.034, +0.263] | **sì** |

Il residuo oltre l'isotipo esclude lo zero su **HIC, SMAC e Titer** e lo include sugli
altri dieci. Su SEC %Monomer e Tonset la sola colonna dell'isotipo raggiunge ρ = +0.405
e +0.389.

**Su Tonset e Tm1 il residuo è indistinguibile da zero** — +0.0025 e +0.0005, con
intervalli stretti attorno allo zero — e lì l'isotipo spiega quasi tutto il Body.
**Tm2 è un caso diverso e non va accomunato ai primi due**: il residuo vale +0.0829
[−0.0064, +0.1818], un intervallo largo che manca lo zero per poco. Dire che su Tm2 il
Body è interamente isotipo non è sostenuto dai dati, ed è precisamente l'affermazione
che [`ADDENDUM_01_isotype_in_body.md`](ADDENDUM_01_isotype_in_body.md) ritira. Resta
un'ipotesi esplorativa, non una conclusione.

Questa decomposizione ha poi trovato una corrispondenza indipendente nella validazione
esterna: i tre saggi che su GDPa1 poggiavano di più sull'isotipo sono fra quelli che su
GDPa3 — dove l'isotipo è costante — non trasferiscono.
→ [`gdpa3_external_validation.md`](gdpa3_external_validation.md)

## Limiti

- Un effetto sotto l'MDE non è un effetto assente. Tre dei quattro contrasti
  confermatori stanno lì.
- La decomposizione del Body è esplorativa, con intervalli non corretti per molteplicità.
- I cluster di B-primary sono una **ricostruzione** a soglia 0.15: GDPa1 v1.2 non
  distribuisce l'appartenenza ai cluster, solo l'assegnazione ai fold. 197 cluster, 10
  a cavallo fra fold.
- Il confronto fra le ampiezze dei tre bootstrap (B-narrow 0.91–1.00×, B-wide
  0.85–1.03× rispetto a B-primary) mostra che la dipendenza non morde su questi dati.
  Non certifica retroattivamente nessun intervallo pubblicato in precedenza.
