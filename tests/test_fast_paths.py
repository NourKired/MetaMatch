"""Les chemins rapides rendent les mêmes méta-features que les implémentations d'origine.

- rapidfuzz (Levenshtein, OSA, LCS, Jaro) contre les boucles Python ;
- H0 par arbre couvrant minimal contre ripser ;
- recouvrement des nuages en NumPy contre sklearn.NearestNeighbors ;
- giotto-ph contre ripser (H0, H1, H2) ;
- ``needed`` : seules les features demandées, aux mêmes valeurs.
"""

import random
import string

import numpy as np
import pytest

from metamatch.meta_features import syntax as S
from metamatch.meta_features import topological as T

rng = np.random.default_rng(0)


def _texts(n=200):
    r = random.Random(0)
    alphabet = string.ascii_lowercase + "éè _-0123456789"
    out = ["".join(r.choice(alphabet) for _ in range(r.randint(0, 120))) for _ in range(n)]
    return out + ["", "", "abc", "abc"]


def _clouds(n=20):
    clouds = [rng.normal(size=(rng.integers(3, 40), 16)) for _ in range(n)]
    dup = clouds[0]
    return clouds + [np.vstack([dup, dup])]  # points confondus : colonne comparée à elle-même


@pytest.mark.skipif(not S.HAS_RAPIDFUZZ, reason="rapidfuzz absent")
def test_edit_distances_match_pure_python(monkeypatch):
    texts = _texts()
    pairs = list(zip(texts, reversed(texts)))
    fast = [(S.levenshtein(a, b), S.damerau_osa(a, b), S.lcs_length(a, b), S.jaro(a, b), S.jaro_winkler(a, b))
            for a, b in pairs]
    monkeypatch.setattr(S, "HAS_RAPIDFUZZ", False)
    slow = [(S.levenshtein(a, b), S.damerau_osa(a, b), S.lcs_length(a, b), S.jaro(a, b), S.jaro_winkler(a, b))
            for a, b in pairs]
    assert np.allclose(np.array(fast), np.array(slow), atol=1e-12)


@pytest.mark.skipif(not T.HAS_RIPSER, reason="ripser absent")
def test_h0_mst_matches_ripser():
    from ripser import ripser
    for c in _clouds()[:-1]:
        ref = ripser(c, maxdim=0)["dgms"][0]
        new = T.h0_diagram_mst(c)
        assert T.h0_count(ref) == T.h0_count(new)
        assert np.allclose(np.sort(ref[np.isfinite(ref[:, 1]), 1]), np.sort(new[np.isfinite(new[:, 1]), 1]), atol=1e-5)
        assert abs(T.persistence_entropy(ref) - T.persistence_entropy(new)) < 1e-5


@pytest.mark.skipif(not T.HAS_RIPSER, reason="ripser absent")
def test_h0_mst_duplicates_entropy_only():
    """Points confondus : ripser (distances en float32) garde des paires de vie ~1e-7 que l'arbre
    couvrant, exact, n'a pas. Le compte H0 diffère, l'entropie reste la même."""
    from ripser import ripser
    c = _clouds()[-1]
    assert abs(T.persistence_entropy(ripser(c, maxdim=0)["dgms"][0]) - T.persistence_entropy(T.h0_diagram_mst(c))) < 1e-5


def test_overlap_matches_sklearn():
    from sklearn.neighbors import NearestNeighbors

    def ref(a, b):
        ea = NearestNeighbors(n_neighbors=2).fit(a).kneighbors(a)[0][:, 1]
        eb = NearestNeighbors(n_neighbors=2).fit(b).kneighbors(b)[0][:, 1]
        oa = float(np.mean(NearestNeighbors(n_neighbors=1).fit(b).kneighbors(a)[0][:, 0] <= ea))
        ob = float(np.mean(NearestNeighbors(n_neighbors=1).fit(a).kneighbors(b)[0][:, 0] <= eb))
        return 0.5 * (oa + ob), oa, ob

    cl = _clouds()
    for a, b in zip(cl, cl[1:]):
        assert np.allclose(T.overlap_percentage_3d(a, b), ref(a, b))


@pytest.mark.skipif(not (T.HAS_GPH and T.HAS_RIPSER), reason="giotto-ph ou ripser absent")
def test_gph_matches_ripser():
    from ripser import ripser
    for c in _clouds(8):
        ref, new = ripser(c, maxdim=2)["dgms"], T.compute_persistence_diagram(c, maxdim=2)
        for d in range(3):
            a, b = np.sort(ref[d], axis=0), np.sort(new[d], axis=0)
            assert a.shape == b.shape
            f = np.isfinite(a)
            assert np.allclose(a[f], b[f], atol=1e-5)


@pytest.mark.skipif(not T.check_tda_available(), reason="TDA absent")
def test_needed_returns_same_values():
    a, b = rng.normal(size=(30, 16)), rng.normal(size=(25, 16))
    full = T.compute_topological_features(a, b)
    for needed in (["tda_h0_entropy_combined"], ["tda_h1_count_combined", "tda_overlap_sym"], ["tda_h0_bottleneck"]):
        part = T.compute_topological_features(a, b, needed=needed)
        assert set(part) == set(needed)
        for k in needed:
            assert abs(part[k] - full[k]) < 1e-5
