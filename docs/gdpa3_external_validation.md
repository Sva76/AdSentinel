# Validazione esterna su GDPa3

Eseguita il 2026-12-16 secondo il §7 del protocollo congelato v3.2.
Notebook: [`../notebooks/AdSentinel_gdpa3_external.ipynb`](../notebooks/AdSentinel_gdpa3_external.ipynb).
Bundle congelato SHA-256 `5392335b9f550df09e7fea4e128888e9023064e3c66239f2ac6753efa6c092d2`, 14 membri.

## Come è stato protetto l'ordine

Le etichette di GDPa3 sono rimaste chiuse fino al completamento dei punti 1–5 del §7.3.
Il CSV di GDPa3 contiene sequenze ed etichette nello stesso file, quindi il sigillo è
stato fatto separando il file e legando la copia sigillata al CSV di origine con due
hash. La cella di apertura **ricalcola** l'hash del bundle, verifica che tutti i membri
dichiarati siano nell'archivio, confronta gli hash dei moduli di scoring con quelli
registrati, e legge predizioni e procedura **dall'archivio** e non dalla memoria. Senza
queste condizioni non parte.

Il notebook è passato per tre revisioni statiche esterne prima dell'esecuzione, che
hanno prodotto quattordici correzioni.

## Endpoint 1 — livello per saggio

Dodici saggi appaiati fra GDPa1 e GDPa3. Purity non ha corrispondente in GDPa3, ed era
l'endpoint senza ranking riproducibile. Intervalli percentile su 10 000 ricampionamenti
degli 80 anticorpi. Nessuna correzione per molteplicità: non è una famiglia
confermatoria, è una descrizione.

| Saggio | n | ρ | IC 95% | configurazione | esclude 0 |
|---|---|---|---|---|---|
| HAC | 61 | +0.492 | [+0.274, +0.672] | full_esm | **sì** |
| PR_Ova | 80 | +0.439 | [+0.233, +0.614] | full_esm | **sì** |
| HIC | 79 | +0.405 | [+0.206, +0.578] | full_esm | **sì** |
| Tm2 | 74 | +0.303 | [+0.089, +0.496] | full_esm | **sì** |
| AC-SINS_pH6.0 | 80 | +0.248 | [+0.040, +0.441] | full_esm | **sì** |
| SMAC | 80 | +0.231 | [+0.017, +0.419] | full_esm | **sì** |
| PR_CHO | 80 | +0.229 | [+0.000, +0.437] | full_esm | **sì** |
| AC-SINS_pH7.4 | 80 | +0.209 | [-0.012, +0.407] | full_esm | no |
| Titer | 80 | +0.070 | [-0.153, +0.290] | full_esm | no |
| Tm1 | 80 | +0.035 | [-0.202, +0.269] | body50_pinze | no |
| Tonset | 80 | +0.012 | [-0.208, +0.241] | full_esm | no |
| SEC %Monomer | 80 | -0.129 | [-0.340, +0.093] | full_esm | no |

**Sette saggi su dodici escludono lo zero.** PR_CHO per un soffio, con limite inferiore
+0.0004. SEC %Monomer è l'unico negativo.

## Portata: nessun vicino prossimo

L'identità massima di un anticorpo di GDPa3 verso tutto il training è **88,1%**. Lo
strato `>90%` fissato in anticipo dal §7.1 è **vuoto**: 49 anticorpi sotto l'80%, 31 fra
80 e 90.

Questo **esclude la duplicazione, non la somiglianza**, ed è la formulazione che usa il
protocollo congelato. Un anticorpo all'88% di identità resta un parente stretto: il
risultato non esclude che il modello si appoggi ai vicini, esclude che stia rileggendo
righe su cui è stato addestrato. Fra i due strati popolati non c'è vantaggio sistematico
per quello più vicino al training, il che è un indizio contro l'effetto vicinato senza
chiuderlo.

Zero coppie VH|VL di GDPa3 coincidono con una di GDPa1, su zero VH e zero VL identici.

## Confronto con la letteratura

Jiang et al. 2026, *J. Chem. Inf. Model.* 66(18) 11882–11894,
[10.1021/acs.jcim.6c02385](https://doi.org/10.1021/acs.jcim.6c02385), hanno modellato
GDPa1 per singolo saggio con descrittori fisico-chimici ed embedding VH/VL congelati, e
validato su GDPa3. I valori vengono dalla Tabella S3 del materiale supplementare, che è
liberamente accessibile. I vincitori della competizione vengono dal resoconto ufficiale,
van Niekerk et al. 2026, *mAbs* 18(1) 2634216,
[10.1080/19420862.2026.2634216](https://doi.org/10.1080/19420862.2026.2634216).

| Saggio | AdSentinel | Jiang desc. | Jiang seq. | Jiang ibrido | vincitore |
|---|---|---|---|---|---|
| HIC | +0.405 | +0.452 | +0.551 | +0.558 | +0.708 |
| Tm2 | +0.303 | +0.110 | +0.127 | +0.041 | +0.392 |
| PR_CHO | +0.229 | +0.066 | +0.044 | +0.116 | +0.337 |
| AC-SINS_pH7.4 | +0.209 | +0.182 | +0.100 | +0.235 | +0.356 |
| Titer | +0.070 | — | — | — | +0.310 |
| Tm1 | +0.035 | +0.083 | +0.121 | +0.063 | — |
| Tonset | +0.012 | +0.056 | +0.089 | -0.024 | — |
| SEC %Monomer | -0.129 | -0.064 | -0.058 | -0.112 | — |

Sui sette saggi appaiati con Jiang la media di AdSentinel è **+0.152** contro +0.126,
+0.139 e +0.125 delle tre configurazioni pubblicate. AdSentinel supera il migliore dei
tre su **2 saggi su 7**, Tm2 e PR_CHO, e resta sotto su HIC.

**Contro i vincitori della competizione, sugli stessi 80 anticorpi, AdSentinel è
numericamente sotto su tutti e cinque.** Su Tm2, PR_CHO e AC-SINS pH 7.4 il vincitore
cade dentro l'intervallo di AdSentinel; su HIC e Titer cade fuori.

Che un valore cada fuori da un intervallo **non è un test appaiato della differenza**, ed
è un'affermazione più debole: i valori dei vincitori sono stime singole la cui incertezza
non è riportata, e un confronto corretto richiederebbe le loro predizioni per anticorpo,
che non sono pubbliche. Il distacco su HIC e Titer è quindi osservato, non dimostrato.

## Limiti statistici, dichiarati

- **Nessun intervallo sulle differenze rispetto a Jiang.** Quel lavoro pubblica stime
  puntuali senza incertezza, quindi il confronto fra le medie non ha un test associato.
  La parola corretta è *comparabile*, non *migliore*.
- **I vincitori sono un massimo su 113 squadre per saggio**, una statistica
  ottimisticamente distorta per costruzione. Un modello singolo e pre-registrato non è
  l'oggetto giusto da confrontarci senza questa avvertenza.
- **Con n = 80 l'MDE di pianificazione è 0.143**, circa tre volte gli effetti di
  interesse. Qualunque confronto fra modelli su questo set è sottodimensionato, ed è il
  motivo per cui il §7 ne ammetteva uno solo.
- **Questo run non testa il vantaggio del Body.** Non esiste un braccio senza Body,
  perché la configurazione è una sola per saggio e il §7 non ne ammetteva una seconda.

## Endpoint 2 — linker appaiato

Embedding con linker contro embedding senza, stesso ricampionamento per i due bracci.
Un delta negativo significa che la versione **con** linker, quella appaiata al training,
è migliore. Dichiarato in anticipo come probabilmente inconcludente.

| Saggio | Δρ (senza − con) | IC 95% appaiato | esclude 0 |
|---|---|---|---|
| HAC | -0.064 | [-0.181, +0.032] | no |
| PR_Ova | -0.123 | [-0.238, -0.009] | **sì** |
| HIC | +0.022 | [-0.057, +0.101] | no |
| Tm2 | -0.245 | [-0.413, -0.082] | **sì** |
| AC-SINS_pH6.0 | -0.119 | [-0.330, +0.096] | no |
| SMAC | -0.060 | [-0.220, +0.100] | no |
| PR_CHO | -0.034 | [-0.125, +0.048] | no |
| AC-SINS_pH7.4 | -0.040 | [-0.234, +0.164] | no |
| Titer | -0.086 | [-0.280, +0.104] | no |
| Tm1 | +0.103 | [-0.044, +0.260] | no |
| Tonset | +0.045 | [-0.193, +0.275] | no |
| SEC %Monomer | +0.005 | [-0.208, +0.219] | no |

Due intervalli su dodici escludono lo zero, entrambi nella stessa direzione: PR_Ova e
Tm2. Otto delta su dodici sono negativi, mediana −0.050, ma il test sui segni dà p = 0.39
e i saggi non sono indipendenti. Due su dodici al 95% nominale è vicino a quanto darebbe
il caso, e PR_Ova passa per un soffio; il delta di Tm2 è però 1,7 volte l'MDE e il suo
intervallo sta lontano dallo zero.

Lettura onesta: **coerente** con l'ipotesi del disallineamento documentata in
[`../data/README.md`](../data/README.md), con un saggio difficile da liquidare. Resta
quello che era stato pre-registrato. Il braccio senza linker è rigenerato con la stessa
ricetta, non sono gli stessi byte dell'archivio privato della sottomissione: lo
approssima, non lo riproduce.

## L'isotipo nel modello congelato

Su GDPa3 tutti gli 80 anticorpi sono IgG1, quindi le tre colonne one-hot dell'isotipo
hanno varianza nulla e non possono contribuire al ranking. Non è però una traslazione:
il modello è addestrato dove l'isotipo varia, quindi gli alberi contengono split su
quelle colonne e sugli 80 instradano tutti dallo stesso ramo.

| Saggio | split totali | su isotipo | quota split | quota guadagno |
|---|---|---|---|---|
| SEC %Monomer | 1212 | 39 | 0.0322 | 0.4331 |
| Tonset | 1294 | 22 | 0.0170 | 0.0833 |
| Tm1 | 1245 | 24 | 0.0193 | 0.0271 |
| Tm2 | 1301 | 4 | 0.0031 | 0.0236 |
| SMAC | 1085 | 13 | 0.0120 | 0.0150 |
| PR_Ova | 1316 | 22 | 0.0167 | 0.0080 |
| AC-SINS_pH6.0 | 1220 | 17 | 0.0139 | 0.0076 |
| HAC | 1118 | 6 | 0.0054 | 0.0029 |
| Titer | 1279 | 5 | 0.0039 | 0.0012 |
| AC-SINS_pH7.4 | 1311 | 3 | 0.0023 | 0.0005 |
| PR_CHO | 1294 | 5 | 0.0039 | 0.0001 |
| HIC | 1295 | 2 | 0.0015 | 0.0000 |

SEC %Monomer, l'unico saggio con ρ negativo, è anche quello che aveva messo il **43,3%
del guadagno** sull'isotipo. Tonset e Tm1 seguono. I tre saggi che su GDPa1 poggiavano di
più sull'isotipo sono fra quelli che qui non trasferiscono, e la correlazione di rango
fra quota di guadagno e ρ vale −0.476. Con dodici saggi il test per permutazione dà però
p = 0.12: **coerente con la decomposizione del Body, non una conferma.**

## Riproducibilità degli embedding

L'inferenza ESM-2 da sequenza è stata confrontata con i 246 vettori di training
pubblicati, uno per uno: coseno minimo **0.9999999999997**, scarto assoluto massimo
3.8 × 10⁻⁶, cioè rumore di precisione float32. Questo chiude il punto 1 dei *Still open*
di [`../data/README.md`](../data/README.md), aperto da dicembre: la ricetta documentata è
quella con cui i vettori furono generati, verificata contro il modello e non più soltanto
contro i tensori salvati.

## Che cosa non è qui

Nessun dato GDPa3, nessuna etichetta, nessun embedding e nessun modello addestrato è
ridistribuito in questo repository. Il bundle congelato li contiene ed è rimasto privato.
I numeri sopra sono risultati calcolati sul dataset, non il dataset.
