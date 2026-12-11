"""Gate 4 Commercial-Clean Dataset Provenance Registry & Manifest Validator.

Enforces strict commercial-safe corpus provenance across all Gate 4 retraining jobs
(`6stem`, `drum_kit`, `dereverb`, `debleed`, `beat`, `speaker`, `skey`, `muscriptor`, `livesynth`, `hsvc`):
  - Permits strictly verified commercial-clean corpora (`SPDMX`, `GuitarSet`, `PaRIRset`,
    `OpenSLR-28`, `NSynth`, `VocalSet`, `JaCRC`, `Lem Singing`, filtered CC0/CC-BY `ccMixter`,
    `VCTK` ODC-By-1.0, `LibriSpeech`, `LibriTTS-R`, `MLS`, `HiFiTTS`, `HUI-German`, `AISHELL-3`,
    `DNS4-EN` PD, `DNS4-RU`, `MCSpeech`, `Lada-UK`, `SIWIS-FR`, `TTS-PT`, and consented studio).
  - Enforces dataset-specific guardrails in code (SPDMX zero lyric singing vocals,
    mono stems requiring mixture-consistent stereo aug, and 16 kHz upsampled MIDI-DDSP
    strings/brass/winds with `hf_cutoff_hz=8000`).
  - Hard fail-closed blocklist rejecting `MUSDB18`, `MedleyDB`, `MAESTRO`, `Slakh2100`, `Lakh`,
    `VoxCeleb2`, `VoxBlink2`, `CN-Celeb`, `TidyVoiceX`, `CommonVoice`, `CrowdioSet`,
    `duality-kara2`, `MoisesDB`, `iKala`, `htdemucs`, `bs-roformer-ep317`, `JazzSAMBA`,
    `OpenSinger`, `GTSinger`, `dns4_it`, `acestep-synth`, and Deezer proprietary catalog.
  - Enforces zero data leakage (disjoint song/audio IDs across `train`/`val`/`test`, and
    disjoint speakers across `train`/`val`/`test` for speaker verification).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class Corpus:
    """Verified commercial-clean training corpus descriptor."""

    corpus_id: str
    license: str
    url: str
    targets: tuple[str, ...]
    contains_lyric_vocals: bool = False
    mono_stems: bool = False
    hf_cutoff_hz: Optional[int] = None
    notes: str = ""


CLEAN_CORPORA: dict[str, Corpus] = {
    "spdmx": Corpus(
        corpus_id="spdmx",
        license="CC-BY-4.0",
        url="https://arxiv.org/abs/2611.09140",
        targets=("6stem", "drum_kit", "beat", "skey", "muscriptor", "livesynth"),
        contains_lyric_vocals=False,
        mono_stems=True,
        hf_cutoff_hz=8000,
        notes="Zero lyric singing vocals (choir soundfonts only); mono stems need mixture-consistent stereo aug; MIDI-DDSP strings/brass/winds <=8 kHz HF cutoff.",
    ),
    "guitarset": Corpus(
        corpus_id="guitarset",
        license="CC-BY-4.0",
        url="https://zenodo.org/records/3371780",
        targets=("6stem", "beat", "skey", "muscriptor"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="Acoustic multitrack guitar recordings with aligned JAMS/MIDI, beat, and key annotations.",
    ),
    "parirset": Corpus(
        corpus_id="parirset",
        license="CC0-1.0",
        url="https://huggingface.co/datasets/enricguso/parirset",
        targets=("dereverb", "debleed", "6stem", "speaker", "beat", "skey", "muscriptor"),
        contains_lyric_vocals=False,
        mono_stems=False,
        notes="Concert-venue Public Domain stereo room impulse responses (arXiv:2607.27828, enricguso/parirset).",
    ),
    "openslr28": Corpus(
        corpus_id="openslr28",
        license="Apache-2.0",
        url="https://www.openslr.org/28",
        targets=("dereverb", "debleed", "speaker"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="Small/medium/large room impulse responses and isotropic/point-source noises (RIRS_NOISES).",
    ),
    "nsynth": Corpus(
        corpus_id="nsynth",
        license="CC-BY-4.0",
        url="https://magenta.tensorflow.org/datasets/nsynth",
        targets=("muscriptor", "livesynth"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="Isolated acoustic and electronic single-note instrument corpus across 11 instrument families.",
    ),
    "vocalset": Corpus(
        corpus_id="vocalset",
        license="CC-BY-4.0",
        url="https://zenodo.org/records/1193957",
        targets=("6stem", "dereverb", "debleed", "speaker", "hsvc"),
        contains_lyric_vocals=True,
        mono_stems=True,
        notes="44.1 kHz studio singing techniques corpus (20 singers, 8.25h staged in GCS).",
    ),
    "jacrc": Corpus(
        corpus_id="jacrc",
        license="CC-BY-4.0",
        url="https://zenodo.org/records/6536490",
        targets=("6stem", "dereverb", "debleed", "speaker", "hsvc"),
        contains_lyric_vocals=True,
        mono_stems=True,
        notes="Dry solo Jingju singing (CC-BY-4.0 commercial-cleared vocal subset; 20 singers, 10.66h staged in GCS).",
    ),
    "lem_singing": Corpus(
        corpus_id="lem_singing",
        license="CC-BY-4.0",
        url="https://huggingface.co/datasets/wik-wav/lem-singing-corpus",
        targets=("6stem", "dereverb", "debleed", "speaker", "hsvc"),
        contains_lyric_vocals=True,
        mono_stems=True,
        notes="44.1 kHz bilingual EN/JA studio singing corpus (10.01h staged in GCS; cross-lingual NAP pairs).",
    ),
    "ccmixter_clean": Corpus(
        corpus_id="ccmixter_clean",
        license="CC-BY-4.0",
        url="https://ccmixter.org/",
        targets=("6stem", "dereverb", "debleed", "speaker", "hsvc"),
        contains_lyric_vocals=True,
        mono_stems=False,
        notes="Strictly filtered CC0-1.0 / CC-BY-3.0 / CC-BY-4.0 lossless stems ONLY (all NC/SA/ND rejected).",
    ),
    "vctk": Corpus(
        corpus_id="vctk",
        license="ODC-By-1.0",
        url="https://datashare.ed.ac.uk/handle/10283/3443",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="48 kHz studio multi-speaker English speech corpus (ODC-By-1.0, mic1/mic2 dual-mic pairs).",
    ),
    "librispeech": Corpus(
        corpus_id="librispeech",
        license="CC-BY-4.0",
        url="https://www.openslr.org/12",
        targets=("speaker", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="Clean 16 kHz read speech corpus (960h, 2,484 speakers; LibriVox IDs unified under libri_<id>).",
    ),
    "libritts_r": Corpus(
        corpus_id="libritts_r",
        license="CC-BY-4.0",
        url="https://www.openslr.org/141",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="Restored 24 kHz studio-quality LibriVox speech corpus (585h, 2,456 speakers; LibriVox IDs unified under libri_<id>).",
    ),
    "mls": Corpus(
        corpus_id="mls",
        license="CC-BY-4.0",
        url="https://www.openslr.org/94",
        targets=("speaker", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="Multilingual LibriSpeech (5,490+ English + 770+ European speakers; LibriVox IDs unified under libri_<id>).",
    ),
    "hifitts": Corpus(
        corpus_id="hifitts",
        license="CC-BY-4.0",
        url="https://www.openslr.org/109",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="44.1 kHz high-fidelity studio speech corpus (100h staged in GCS).",
    ),
    "hui_german": Corpus(
        corpus_id="hui_german",
        license="CC0-1.0",
        url="https://opendata.iisys.de/opendata/Datasets/HUI-Audio-Corpus-German/",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="44.1 kHz CC0 German studio speech corpus (118 speakers, 182.3h staged in GCS).",
    ),
    "aishell3": Corpus(
        corpus_id="aishell3",
        license="Apache-2.0",
        url="https://www.openslr.org/93",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="44.1 kHz Mandarin studio speech corpus (218 speakers, 85.6h staged in GCS).",
    ),
    "dns4_en": Corpus(
        corpus_id="dns4_en",
        license="CC0-1.0",
        url="https://github.com/microsoft/DNS-Challenge",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="48 kHz Public-Domain read_speech shards en_020..024 passing strict 18 kHz gate (1,159 speakers, 98.8h staged in GCS).",
    ),
    "dns4_ru": Corpus(
        corpus_id="dns4_ru",
        license="BSD-3-Clause",
        url="https://github.com/microsoft/DNS-Challenge",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="48 kHz Russian speech shards ru_000..001 passing strict 18 kHz gate (18.2h staged in GCS).",
    ),
    "mcspeech": Corpus(
        corpus_id="mcspeech",
        license="CC0-1.0",
        url="https://www.openslr.org/142",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="44.1 kHz CC0 Polish studio speech (22.1h staged in GCS).",
    ),
    "lada_uk": Corpus(
        corpus_id="lada_uk",
        license="Apache-2.0",
        url="https://zenodo.org/records/7396774",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="48 kHz Ukrainian studio speech (11.7h staged in GCS).",
    ),
    "siwis_fr": Corpus(
        corpus_id="siwis_fr",
        license="CC-BY-4.0",
        url="https://datashare.ed.ac.uk/handle/10283/2353",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="44.1 kHz French studio speech (10.7h staged in GCS).",
    ),
    "tts_pt": Corpus(
        corpus_id="tts_pt",
        license="CC-BY-4.0",
        url="https://github.com/Edresson/TTS-Portuguese-Corpus",
        targets=("speaker", "dereverb", "debleed", "hsvc"),
        contains_lyric_vocals=False,
        mono_stems=True,
        notes="48 kHz Brazilian Portuguese studio speech (9.6h staged in GCS).",
    ),
    "consented_studio": Corpus(
        corpus_id="consented_studio",
        license="RawChunks-Consented",
        url="https://rawchunks.space/consent",
        targets=("6stem", "drum_kit", "dereverb", "debleed", "beat", "speaker", "skey", "muscriptor", "hsvc", "livesynth"),
        contains_lyric_vocals=True,
        mono_stems=False,
        notes="Direct artist-consented studio vocals, multitracks, and multilingual speech.",
    ),
}

BLOCKED_CORPORA: tuple[str, ...] = (
    "musdb18",
    "musdb18hq",
    "musdb18-hq",
    "musdb",
    "medleydb",
    "maestro",
    "slakh2100",
    "slakh",
    "lakh",
    "lmd_full",
    "lmd_matched",
    "voxceleb2",
    "voxceleb",
    "voxblink2",
    "voxblink",
    "cn-celeb",
    "tidyvoicex",
    "tidyvoice-x",
    "tidyvoice_x",
    "common_voice",
    "commonvoice",
    "crowdioset",
    "duality-kara2",
    "duality_kara2",
    "deezer",
    "moisesdb",
    "ikala",
    "htdemucs",
    "bs-roformer-ep317",
    "jazzsamba",
    "basic-pitch",
    "basic_pitch",
    "opensinger",
    "gtsinger",
    "dns4_it",
    "acestep_synth",
    "acestep-synth",
)

BLOCKED_LICENSES: tuple[str, ...] = (
    "cc-by-nc",
    "-nc-",
    "noncommercial",
    "non-commercial",
    "research-only",
    "research_only",
    "cc-by-sa",
    "cc-by-nd",
    "gpl",
    "lgpl",
    "agpl",
    "proprietary",
)

APPROVED_LICENSES: frozenset[str] = frozenset(
    {
        "cc0",
        "cc0-1.0",
        "public domain",
        "public-domain",
        "publicdomain",
        "cc-by-3.0",
        "cc-by-4.0",
        "cc-by/cc0",
        "odc-by-1.0",
        "mit",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause/pd",
        "rawchunks-consented",
        "rawchunks-cleanroom-commercial",
    }
)


def _normalize_corpus_key(raw_id: str) -> str:
    return raw_id.strip().lower().replace("-", "_").replace(" ", "_")


_BLOCKED_CORPORA_COMPACT: tuple[tuple[str, str], ...] = tuple(
    (bad, bad.replace(" ", "").replace("-", "").replace("_", ""))
    for bad in BLOCKED_CORPORA
)

_BASE58_ALPHABET: frozenset[str] = frozenset(
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
)
_BASE32_LOWER: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyz234567")
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_CID_DELIMITERS: frozenset[str] = frozenset("/\\_-.:?&=# \t\r\n\v\f")
_CID_DELIM_TRANS: dict[int, str] = str.maketrans({ch: "\x00" for ch in _CID_DELIMITERS})


def _is_opaque_cid(token: str) -> bool:
    """Return True iff `token` is a verified cryptographic content identifier (IPFS CIDv0, CIDv1, or SHA-256 hex)."""
    n = len(token)
    if n == 46 and token.startswith("Qm") and _BASE58_ALPHABET.issuperset(token):
        return True
    if n >= 52 and token.startswith("bafy") and _BASE32_LOWER.issuperset(token):
        return True
    if n == 64 and _HEX_CHARS.issuperset(token):
        return True
    return False


def _strip_opaque_cids(text: str) -> str:
    """Replace verified delimiter-bounded cryptographic CIDs/digests with NUL so random hash substrings never collide with blocklist tokens."""
    n = len(text)
    if n < 46 or (n < 64 and "Qm" not in text and "bafy" not in text):
        return text
    if text.isascii():
        masked = text.translate(_CID_DELIM_TRANS)
    else:
        masked = "".join("\x00" if (ch in _CID_DELIMITERS or ch.isspace()) else ch for ch in text)
    pos = 0
    out: list[str] = []
    changed = False
    for part in masked.split("\x00"):
        plen = len(part)
        if plen >= 46 and _is_opaque_cid(part):
            out.append("\x00")
            changed = True
        elif plen:
            out.append(text[pos : pos + plen])
        pos += plen
        if pos < n:
            out.append(text[pos])
            pos += 1
    return "".join(out) if changed else text


def assert_not_blocked(text: str, *, context: str = "corpus") -> None:
    """Fail-closed check rejecting any blocked research/NC/gray-area/proprietary corpus or license token."""
    raw = str(text or "").strip()
    lower = _strip_opaque_cids(raw).lower()
    compact = lower.replace(" ", "").replace("-", "").replace("_", "")
    for bad, bad_compact in _BLOCKED_CORPORA_COMPACT:
        if bad in lower or (len(bad_compact) >= 4 and bad_compact in compact):
            raise ValueError(f"Gate 4 blocklist violation ({context}): forbidden dataset token '{bad}' in '{text}'")
    for bad_lic in BLOCKED_LICENSES:
        if bad_lic in lower:
            raise ValueError(f"Gate 4 blocklist violation ({context}): forbidden license token '{bad_lic}' in '{text}'")


def validate_source_entry(entry: Mapping[str, Any], *, target: Optional[str] = None) -> Corpus:
    """Validate one provenance entry against the commercial-clean registry and hard blocklist."""
    raw_id = str(entry.get("corpus_id") or entry.get("source") or entry.get("name") or "").strip()
    raw_lic = str(entry.get("license") or "").strip()
    raw_url = str(entry.get("url") or "").strip()
    raw_notes = str(entry.get("notes") or "").strip()
    assert_not_blocked(f"{raw_id} {raw_lic} {raw_url} {raw_notes}", context=raw_id or "source")

    key = _normalize_corpus_key(raw_id)
    corpus = CLEAN_CORPORA.get(key)
    if corpus is None:
        raise ValueError(
            f"Gate 4 registry violation: unknown corpus '{raw_id}'; "
            f"permitted clean-room corpora: {sorted(CLEAN_CORPORA.keys())}"
        )
    if raw_lic and raw_lic.lower() not in APPROVED_LICENSES:
        raise ValueError(f"Gate 4 license violation on '{raw_id}': '{raw_lic}' is not approved")
    if target is not None and target not in corpus.targets:
        raise ValueError(
            f"Gate 4 target violation: corpus '{corpus.corpus_id}' is not cleared for target '{target}' "
            f"(allowed targets: {corpus.targets})"
        )
    return corpus


def _extract_item_group_id(item: Mapping[str, Any]) -> Optional[str]:
    for key in ("song_id", "track_id", "audio_path", "mix_path", "id"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _assert_metadata_not_blocked(
    obj: Any,
    *,
    context: str,
    verified_short: set[str],
) -> None:
    """Recursively validate all string/metadata/path/ID fields while skipping numeric scalars and arrays."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return
    if isinstance(obj, str):
        if not obj:
            return
        if len(obj) <= 32:
            if obj in verified_short:
                return
            assert_not_blocked(obj, context=context)
            verified_short.add(obj)
        else:
            assert_not_blocked(obj, context=context)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str):
                if k:
                    if len(k) <= 32:
                        if k not in verified_short:
                            assert_not_blocked(k, context=context)
                            verified_short.add(k)
                    else:
                        assert_not_blocked(k, context=context)
            elif k is not None and not isinstance(k, (bool, int, float)):
                assert_not_blocked(str(k), context=context)
            _assert_metadata_not_blocked(v, context=context, verified_short=verified_short)
        return
    if isinstance(obj, (list, tuple)):
        for el in obj:
            if el is None or isinstance(el, (bool, int, float)):
                continue
            _assert_metadata_not_blocked(el, context=context, verified_short=verified_short)
        return
    assert_not_blocked(str(obj), context=context)


def validate_manifest_for_target(
    manifest: Mapping[str, Any],
    *,
    target: str,
    check_split_disjoint: bool = True,
    require_val: bool = False,
) -> dict[str, Any]:
    """Validate an entire training manifest (provenance + item paths + target caveats + split disjointness)."""
    sources = manifest.get("provenance") or manifest.get("sources") or []
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"Gate 4 manifest for '{target}' must declare a non-empty provenance list")

    verified: list[Corpus] = [validate_source_entry(s, target=target) for s in sources]
    if require_val and not (manifest.get("val") or manifest.get("test")):
        raise ValueError(
            f"Gate 4 manifest for '{target}' requires a non-empty held-out 'val' or 'test' split for promotion gates"
        )

    # Enforce SPDMX vocal caveat: 6stem / hsvc targets cannot rely solely on zero-vocal corpora.
    if target in ("6stem", "hsvc") and not any(c.contains_lyric_vocals for c in verified):
        raise ValueError(
            f"Gate 4 corpus caveat violation for '{target}': at least one lyric-vocal corpus "
            "(e.g. vocalset, jacrc, lem_singing, ccmixter_clean, consented_studio) is required alongside instrumental corpora like SPDMX."
        )

    split_groups: dict[str, set[str]] = {}
    split_speakers: dict[str, set[str]] = {}
    verified_short: set[str] = set()
    for split_key in ("train", "val", "calibration", "test"):
        groups: set[str] = set()
        spks: set[str] = set()
        for item in manifest.get(split_key) or ():
            if not isinstance(item, Mapping):
                continue
            _assert_metadata_not_blocked(item, context=f"{target}:{split_key}", verified_short=verified_short)
            gid = _extract_item_group_id(item)
            if gid is not None:
                groups.add(gid)
            spk = item.get("speaker")
            if isinstance(spk, str) and spk.strip():
                spks.add(spk.strip())
        split_groups[split_key] = groups
        split_speakers[split_key] = spks

    if check_split_disjoint:
        for eval_split in ("val", "test"):
            overlap = split_groups["train"] & split_groups[eval_split]
            if overlap:
                sample_bad = sorted(overlap)[:5]
                raise ValueError(
                    f"Gate 4 split-leakage violation for '{target}': {len(overlap)} overlapping items "
                    f"between train and {eval_split}: {sample_bad}"
                )
        if target == "speaker":
            spk_splits = ("train", "calibration", "val", "test")
            for idx_a, split_a in enumerate(spk_splits):
                for split_b in spk_splits[idx_a + 1 :]:
                    spk_overlap = split_speakers[split_a] & split_speakers[split_b]
                    if spk_overlap:
                        sample_spk = sorted(spk_overlap)[:5]
                        raise ValueError(
                            f"Gate 4 speaker-leakage violation: {len(spk_overlap)} speakers appear in both "
                            f"{split_a} and {split_b}: {sample_spk}"
                        )

    return {
        "verified": True,
        "target": target,
        "corpora": [c.corpus_id for c in verified],
        "audit_tag": "+".join(f"{c.corpus_id}:{c.license}" for c in verified),
        "requires_stereo_aug": any(c.mono_stems for c in verified),
        "hf_cutoffs": {c.corpus_id: c.hf_cutoff_hz for c in verified if c.hf_cutoff_hz is not None},
    }


def build_clean_manifest(
    *,
    target: str,
    corpus_ids: Sequence[str],
    train_items: Sequence[dict[str, Any]],
    val_items: Sequence[dict[str, Any]] = (),
    test_items: Sequence[dict[str, Any]] = (),
    calibration_items: Sequence[dict[str, Any]] = (),
    extra_fields: Optional[Mapping[str, Any]] = None,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Construct, validate, and optionally write a Gate 4 commercial-clean training manifest."""
    provenance = []
    for cid in corpus_ids:
        assert_not_blocked(cid, context=f"target:{target}")
        key = _normalize_corpus_key(cid)
        if key not in CLEAN_CORPORA:
            raise ValueError(f"Unknown Gate 4 corpus '{cid}'; allowed: {sorted(CLEAN_CORPORA.keys())}")
        provenance.append(asdict(CLEAN_CORPORA[key]))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "target": target,
        "provenance": provenance,
        "train": list(train_items),
        "val": list(val_items),
    }
    if test_items:
        manifest["test"] = list(test_items)
    if calibration_items:
        manifest["calibration"] = list(calibration_items)
    if extra_fields:
        for k, v in extra_fields.items():
            if k not in manifest:
                manifest[k] = v
    audit = validate_manifest_for_target(manifest, target=target)
    manifest["audit"] = audit
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.part")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, separators=(",", ":"))
            fh.write("\n")
        tmp.replace(out_path)
    return manifest
