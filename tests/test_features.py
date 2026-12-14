import numpy as np
import pytest

from adsentinel.features import aa_fraction, net_charge


def test_aa_fraction_basic():
    """
    Controlla che aa_fraction dia il valore atteso
    su una sequenza semplice.
    """
    seq = "ACDE"  # 4 amminoacidi, uno solo è 'A'
    frac_A = aa_fraction(seq, {"A"})
    # 1 su 4 = 0.25
    assert abs(frac_A - 0.25) < 1e-6


@pytest.mark.xfail(
    reason="Disaccordo noto fra test e implementazione: aa_fraction('') "
           "restituisce 0.0, il test si aspetta NaN. 0.0 e' un valore "
           "legittimo ('nessun residuo di quel tipo') e confonde 'dato "
           "assente' con 'frazione zero'. Cambiare il comportamento modifica "
           "le feature prodotte a valle, quindi la decisione e' aperta.",
    strict=True,
)
def test_aa_fraction_empty_returns_nan():
    """
    Sequenza vuota -> deve restituire NaN.
    """
    val = aa_fraction("", {"A"})
    assert np.isnan(val)


def test_net_charge_balanced_is_zero():
    """
    Sequenza con 1 positivo (K) e 1 negativo (E),
    lunghezza 3 -> (1 - 1)/3 = 0

    NOTA: la versione precedente usava "KED", ma D e' anch'esso negativo,
    quindi i negativi erano due e il valore atteso era -1/3, non 0.
    """
    seq = "KEA"
    q = net_charge(seq)
    assert abs(q) < 1e-6


def test_net_charge_positive_sequence():
    """
    Solo residui positivi -> carica media > 0
    """
    seq = "KKKRR"
    q = net_charge(seq)
    assert q > 0


# --- Regressione: il percorso heldout (dicembre 2026) ---------------------------


def test_isotype_onehot_is_aligned_between_frames():
    """L'isotipo deve significare la stessa cosa in addestramento e in predizione.

    Prima veniva codificato con pd.get_dummies su ciascun frame separatamente: il
    training (IgG1/IgG2/IgG4) dava 9 feature globali, l'heldout della competizione
    (100% IgG1) ne dava 7, e predict.py moriva su un mismatch di forma.
    """
    import pandas as pd

    from adsentinel.features import build_global_features

    cols = ["antibody_name", "vh_protein_sequence", "vl_protein_sequence", "hc_subtype"]
    train = pd.DataFrame(
        [["a", "QVKLQ", "DIELT", "IgG1"],
         ["b", "QVKLQ", "DIELT", "IgG2"],
         ["c", "QVKLQ", "DIELT", "IgG4"]],
        columns=cols,
    )
    heldout = pd.DataFrame(
        [["x", "QVKLQ", "DIELT", "IgG1"],
         ["y", "QVKLQ", "DIELT", "IgG1"]],
        columns=cols,
    )

    Xt = build_global_features(train)
    Xh = build_global_features(heldout)

    assert Xt.shape[1] == Xh.shape[1], "stesso numero di colonne globali"

    # ...e la colonna di IgG1 deve stare nella stessa posizione in entrambi.
    iso_t = Xt[:, -3:]
    iso_h = Xh[:, -3:]
    assert np.array_equal(iso_t[0], np.array([1.0, 0.0, 0.0]))
    assert np.array_equal(iso_h[0], np.array([1.0, 0.0, 0.0]))
    assert np.array_equal(iso_h[1], np.array([1.0, 0.0, 0.0]))


def test_isotype_outside_the_fixed_list_warns_and_stays_zero():
    """Un isotipo sconosciuto non deve allargare la matrice in silenzio."""
    import pandas as pd

    from adsentinel.features import build_global_features

    df = pd.DataFrame(
        [["a", "QVKLQ", "DIELT", "IgG3"]],
        columns=["antibody_name", "vh_protein_sequence", "vl_protein_sequence", "hc_subtype"],
    )
    with pytest.warns(UserWarning, match="isotype"):
        X = build_global_features(df)

    assert X.shape[1] == 9
    assert np.array_equal(X[0, -3:], np.zeros(3))


def test_missing_esm_embeddings_raise_instead_of_zero_filling(tmp_path):
    """Un embedding mancante deve far fallire la pipeline, non diventare zeri.

    Nessuno degli 80 anticorpi dell'heldout della competizione compare nel file di
    vettori: lo zero-fill silenzioso produceva un blocco ESM interamente nullo e
    predizioni quasi costanti, che venivano comunque scritte come submission.
    """
    import pandas as pd

    from adsentinel.features import build_esm_features

    vectors = tmp_path / "vectors.csv"
    pd.DataFrame(
        {"label": ["a"], **{f"d{i}": [0.1] for i in range(4)}}
    ).to_csv(vectors, index=False)

    present = pd.DataFrame({"antibody_name": ["a"]})
    assert build_esm_features(present, esm_path=vectors).shape == (1, 4)

    absent = pd.DataFrame({"antibody_name": ["a", "unknown-antibody"]})
    with pytest.raises(ValueError, match="No ESM-2 embedding"):
        build_esm_features(absent, esm_path=vectors)
