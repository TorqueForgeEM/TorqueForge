"""Grades whose database id was changed: projects saved with an earlier id open with the same material.

* ``_RENAMED``: the earlier ids, kept as the first 12 hex digits of their SHA-256; the data of the grades did not change.
* ``MERGED``: grades that were replaced by a generic one with slightly different data (cobalt-iron: one grade per
  strength class and sheet thickness; thin NO steel: one grade per thickness). Their results have to be computed again
  (:func:`merged_grades`).
* ``DATA_REVISION``: raised when the data of grades change that keep their id. A project file stores the revision; the
  results of an earlier one are not used if it computes with such a grade (:func:`revised_grades`).
"""

from __future__ import annotations

import hashlib

_RENAMED = {
    "6e7c37169005": "cofe17-0.35mm", "d0125b435206": "cofe17-solid", "4eca2fe015d9": "cofe18-solid",
    "d72ce3dfb969": "cofe27-solid", "21e331801f74": "cofe50-a-0.15mm-750c", "862a24ddca55": "cofe50-a-0.15mm-880c",
    "80bba90e4883": "cofe50-a-0.20mm-750c", "677d068f6bb6": "cofe50-a-0.20mm-880c",
    "6a5721d6fc23": "cofe50-a-0.35mm-750c", "7f48a0d0b4c0": "cofe50-a-0.35mm-880c",
    "10fd07711ee8": "cofe50-a-solid-880c", "cc3a68789b6d": "cofe50-b-0.20mm-750c",
    "0453c73e7743": "cofe50-b-0.20mm-820c", "a53d4660c826": "cofe50-b-0.35mm-750c",
    "cfe8678894c0": "cofe50-b-0.35mm-820c", "e35d9fa4ef1c": "cofe50-c-0.05mm", "c9f839246ecf": "cofe50-c-0.10mm",
    "72cd504acefd": "cofe50-c-0.20mm", "a3d6e0e6ea3a": "cofe50-c-0.35mm", "e45adbf93b20": "cofe50-c-0.50mm",
    "7df8d4863c05": "cofe50-d-0.10mm", "ad46f93093d4": "cofe50-d-0.20mm", "e4516eb26cb9": "cofe50-d-0.35mm",
    "a53da7944c45": "cofe50-d-0.50mm", "107ee98e7465": "cofe50-d-solid-820c", "b1fbe9087954": "cofe50-hs-0.15mm-720c",
    "d3a5ac761155": "cofe50-hs-0.15mm-840c", "0f40bb75520c": "cofe50-hs-0.20mm-720c",
    "4d65f3c34e2c": "cofe50-hs-0.20mm-840c", "602fed232d41": "cofe50-hs-0.35mm-720c",
    "15cb6447fd20": "cofe50-hs-0.35mm-840c", "50e4359a20cb": "fecr-solid", "b9c76c539da0": "m235-35a",
    "3c82b473ed21": "m250-35a", "f5d93780e2f0": "m250-50a", "884f6532bf68": "m270-35a", "fa70a3188c20": "m270-50a",
    "958e7522111f": "m290-50a", "719b1795523b": "m330-35a", "49aea7f6054f": "m400-50a", "d13dbcd9f4de": "m530-50a",
    "680bf5e2d7c0": "m600-50a", "5d7b6ec5320f": "m800-50a", "1340e99f8080": "m940-50a", "7912b7d669a9": "n28ah",
    "da8cea064c84": "n28eh", "99fef059ef61": "n28uh", "ac4946c130ac": "n30ah", "64159a51de22": "n30ahz",
    "c0ecc13ae0ef": "n30eh", "f5f5a0c2e9c6": "n30ehz", "769eb04e4ccf": "n30h", "7eadd286374d": "n30sh",
    "77dbb9258cdf": "n30shz", "08841976696d": "n30uh", "1168e638423e": "n30uhz", "d0761cd1bafe": "n33eh",
    "5391c4ec2054": "n33h", "db2f647d3977": "n33m", "b5c5c25ffbe1": "n33sh", "7804cf6b2c3e": "n33shx",
    "e98c1f1de0ac": "n33shz", "51c007529092": "n33uh", "867a8ce5cd7e": "n33uhz", "54114170e4f4": "n35",
    "347125ace77f": "n35ah", "9e3e2a2a4653": "n35eh", "926ebdd7635b": "n35h", "56e0c2f0c59d": "n35m",
    "1a8b54b35015": "n35mx", "6954b81c94d2": "n35sh", "8480c0898888": "n35shx", "7d058e429afe": "n35shz",
    "346843cc2dda": "n35uh", "e7b2c3bafcfd": "n35x", "0a0fb2adb6a6": "n38", "8127bd5f58d5": "n38eh",
    "00271031b661": "n38ehz", "6fb78d675bd8": "n38h", "5c67287a9cc5": "n38hx", "5dbe60afac87": "n38m",
    "127f7f61b342": "n38sh", "a187526b7504": "n38shx", "345a5c412cd0": "n38shz", "5844d89af14f": "n38uh",
    "17812979e4a0": "n38uhz", "0073f18ff9ed": "n40", "b5caf303f97f": "n40eh", "07895c49085c": "n40h",
    "4f99a8f90df2": "n40hx", "f0cb1d4ea34c": "n40m", "808d28984ca7": "n40sh", "8939b0e83dcf": "n40uh",
    "9d372e8b530d": "n40uhz", "dece761299cc": "n42", "7ee318be88dd": "n42h", "d749378d858b": "n42m",
    "8daf470ed4a9": "n42sh", "91913e3c098a": "n42shx", "d97d88626606": "n42uh", "6bf0480e66f2": "n45",
    "188c5e589bca": "n45h", "3029b5b13da1": "n45hx", "8f08ced696ad": "n45m", "29fc88c1249f": "n45mx",
    "86a1b2d2bf49": "n45sh", "8f40e6ece0d8": "n45shz", "186d3a1794e3": "n45uh", "cc0820bd2879": "n48",
    "516edc8a56e1": "n48h", "4e31bfe90f80": "n48m", "0e0d0d46d345": "n48sh", "4317167ddbae": "n50",
    "ca68fea2558e": "n50h", "ba83a8a6bb14": "n52", "a418654b1ef6": "n55", "382dd6a93cd3": "no20-a",
    "94c070d741ca": "no20-b", "a64a6cd9515d": "no20-c", "348699789ddb": "no25-a", "04863bf1617b": "no25-b",
    "6c93b6d2ac43": "no27-a", "4a1ab627e07c": "no27-b", "61d599a353dd": "no27-c", "dd02f8d616be": "no27-d",
    "a8582df8449d": "no30-a", "cc6a64c8ada9": "no30-b", "13ea505a0ee7": "no32-a", "072e754568fb": "no35-a",
    "89460a911f88": "no35-b", "4fa18a95fd1c": "no35-c", "25a4c4b6cff0": "no35-d", "8997c9465c72": "no35-e",
    "9fdd8c150da3": "no50-hp1", "88bd0ed22018": "no50-hp2", "a2da193577c0": "no50-hp3", "43f08232bcab": "no50-hp4",
}

DATA_REVISION = 2  # 2: calculated generic electrical steels, cobalt-iron and NdFeB grades

MERGED = {  # earlier grade -> the nearest present one (strength class by the final annealing, then the thickness)
    "cofe17-0.35mm": "cofe50-240-0.35mm", "cofe17-solid": "cofe50-240-0.35mm", "cofe18-solid": "cofe50-240-0.35mm",
    "cofe27-solid": "cofe50-240-0.35mm",
    "fecr-solid": "m330-35a",
    "cofe50-a-0.15mm-750c": "cofe50-400-0.20mm", "cofe50-a-0.15mm-880c": "cofe50-240-0.20mm",
    "cofe50-a-0.20mm-750c": "cofe50-400-0.20mm", "cofe50-a-0.20mm-880c": "cofe50-240-0.20mm",
    "cofe50-a-0.35mm-750c": "cofe50-400-0.35mm", "cofe50-a-0.35mm-880c": "cofe50-240-0.35mm",
    "cofe50-a-solid-880c": "cofe50-240-0.50mm",
    "cofe50-b-0.20mm-750c": "cofe50-400-0.20mm", "cofe50-b-0.20mm-820c": "cofe50-400-0.20mm",
    "cofe50-b-0.35mm-750c": "cofe50-400-0.35mm", "cofe50-b-0.35mm-820c": "cofe50-400-0.35mm",
    "cofe50-c-0.05mm": "cofe50-240-0.10mm", "cofe50-c-0.10mm": "cofe50-240-0.10mm",
    "cofe50-c-0.20mm": "cofe50-240-0.20mm", "cofe50-c-0.35mm": "cofe50-240-0.35mm",
    "cofe50-c-0.50mm": "cofe50-240-0.50mm", "cofe50-d-0.10mm": "cofe50-240-0.10mm",
    "cofe50-d-0.20mm": "cofe50-240-0.20mm", "cofe50-d-0.35mm": "cofe50-240-0.35mm",
    "cofe50-d-0.50mm": "cofe50-240-0.50mm", "cofe50-d-solid-820c": "cofe50-240-0.50mm",
    "cofe50-hs-0.15mm-720c": "cofe50-750-0.20mm", "cofe50-hs-0.15mm-840c": "cofe50-400-0.20mm",
    "cofe50-hs-0.20mm-720c": "cofe50-750-0.20mm", "cofe50-hs-0.20mm-840c": "cofe50-400-0.20mm",
    "cofe50-hs-0.35mm-720c": "cofe50-750-0.35mm", "cofe50-hs-0.35mm-840c": "cofe50-400-0.35mm",
}


MERGED |= {f"no{d}-{v}": f"no{d}" for d, vs in (("20", "abc"), ("25", "ab"), ("27", "abcd"), ("30", "ab"), ("32", "a"),
                                                ("35", "abcde")) for v in vs}


def _renamed(grade: str) -> str:
    return _RENAMED.get(hashlib.sha256(grade.encode("utf-8", "replace")).hexdigest()[:12], grade)


def current_id(grade: str) -> str:
    """The present database id of ``grade`` (any other string: as it is)."""
    grade = _renamed(grade)
    return MERGED.get(grade, grade)


def merged_grades(inputs) -> dict[str, str]:
    """The grades the inputs of a project (as read, before :func:`with_current_ids`) compute with and that were replaced
    by one with other data: ``{earlier id: present id}``. A B–H curve counts only with a custom lamination."""
    found: dict[str, str] = {}

    def walk(d):
        for k, v in d.items():
            if isinstance(v, dict):
                if k != "result_inputs":
                    walk(v)
            elif isinstance(v, str) and (k.endswith("_steel") or (
                    k.endswith("_bh") and d.get(f"{k[:-3]}_steel") == "custom")):
                old = _renamed(v)
                if old in MERGED:
                    found[old] = MERGED[old]

    if isinstance(inputs, dict):
        walk(inputs)
    return found


def revised_grades(inputs) -> list[str]:
    """The grades the inputs of a project compute with whose data changed with ``DATA_REVISION`` (present ids): every
    lamination and NdFeB grade of the database, not the ferrites and not own data."""
    from . import magnets, soft_materials

    found: set[str] = set()

    def walk(d):
        for k, v in d.items():
            if isinstance(v, dict):
                if k != "result_inputs":
                    walk(v)
            elif isinstance(v, str):
                if (k.endswith("_steel") or (k.endswith("_bh") and d.get(f"{k[:-3]}_steel") == "custom")) \
                        and v in soft_materials():
                    found.add(v)
                elif k == "magnet" and v in magnets() and magnets()[v].material == "NdFeB":
                    found.add(v)

    if isinstance(inputs, dict):
        walk(inputs)
    return sorted(found)


def with_current_ids(data):
    """``data`` (nested dicts and lists as read from JSON) with the present ids in place of the earlier ones."""
    seen: dict[str, str] = {}

    def walk(x):
        if isinstance(x, str):
            if x not in seen:
                seen[x] = current_id(x)
            return seen[x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(data)
