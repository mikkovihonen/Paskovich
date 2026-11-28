# Third-Party Licenses & Notices

Paskovich source files are licensed under the **Mozilla Public License Version 2.0 (`MPL-2.0`)** (see [LICENSE](LICENSE)).
Under MPL-2.0 Section 3.3 ("Distribution of a Larger Work"), Paskovich bundles or builds upon third-party components under their upstream terms documented below.

---

## 1. Pre-Bundled ML Models & Datasets

- **Clean-Room 6-Stem Drum Separator (`drum_separator_6s.safetensors`):**
  - Architecture: `MelBandRoformer` (`BS-RoFormer`, `MIT License` — Phil Wang); trained clean-room weights: `MPL-2.0` (Paskovich).
  - Training Dataset: **StemGMD** (`https://zenodo.org/records/7860223`, `https://zenodo.org/records/7882857`), by A. I. Mezza, R. Giampiccolo, A. Bernardini, and A. Sarti, **CC-BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>), derived from Magenta's **Groove MIDI Dataset (GMD)** (`CC-BY 4.0`).
- **Clean-Room 10-Role Neural Drum Transcriber (`drum_transcriber_10s.safetensors`):**
  - Code & trained weights: `MPL-2.0` (Paskovich), trained cleanly on **StemGMD** (`CC-BY 4.0`), **Magenta GMD** (`CC-BY 4.0`), and procedural CC0 drum synthesis.
- **Demucs (`htdemucs_ft` & `htdemucs_6s`):** `MIT License` — Copyright (c) Meta Platforms, Inc. and affiliates.
- **Beat This! (`final0.ckpt`):** `MIT License` — Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria.
- **All-In-One / allin1-mlx (`harmonix-fold0..7`):** `MIT License` — Copyright (c) 2023 Taejun Kim (`mir-aidj/all-in-one` & `allin1-mlx`).
- **Basic Pitch (`nmp.onnx`):** `Apache License 2.0` — Copyright 2022 Spotify AB.
- **torchfcpe (`fcpe_c_v001.pt`):** `MIT License` — monophonic neural pitch contour estimation (`bass` & `vocal_melody`).
- **MelBandRoformer Vocals (`melbandroformer_vocals_kj.safetensors`):** `MIT License` — Copyright (c) KimberleyJSN / `ai-toolkit/melbandroformer`.
- **BS-RoFormer Architecture (`lucidrains/BS-RoFormer`):** `MIT License` — Copyright (c) Phil Wang (`lucidrains`).
- **PaSST OpenMIC-2018 Instrument Tagger (`kkoutini/PaSST`):** `Apache License 2.0` (`CC-BY 4.0` OpenMIC-2018 taxonomy).
- **Google DeepMind Magenta RealTime 2 (`MRT2`, `MusicCoCa`, `SpectroStream`):** `Apache License 2.0` code / `CC-BY 4.0` weights (`google/magenta-realtime-2`, bundled `mrt2_small` and optional user-overlay `mrt2_base`).

---

## 2. Bundled FFmpeg Binary (`LGPL-2.1-or-later`)

The standalone `arm64` `ffmpeg 9.1` binary bundled in Paskovich is compiled cleanly from pinned official FFmpeg upstream sources (`https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz`) without `--enable-gpl`, under the **GNU Lesser General Public License v2.1 or later (`LGPL-2.1-or-later`)**.
Exact source version, SHA-256 checksum, and build configuration flags are pinned in `scripts/build_ffmpeg_macos.sh`.

---

## 3. Standalone Python Runtime

- **CPython 3.14 (`python-build-standalone`):** Python Software Foundation License Version 2 (`PSF-2.0`) and upstream stdlib notices (including OpenSSL 3.5.x under `Apache-2.0`).

### Python Runtime Dependencies (`python/analyzer/uv.lock`, excluding dev tools)

| Package | Version | License |
|---|---|---|
| `all-in-one-mlx` | `1.0.14` | `MIT` |
| `annotated-types` | `0.8.0` | `MIT` |
| `antlr4-python3-runtime` | `4.9.3` | `BSD` |
| `anyio` | `4.16.0` | `MIT` |
| `attrs` | `26.1.0` | `MIT` |
| `basic-pitch` | `0.4.0` | `UNKNOWN` |
| `beartype` | `0.23.1` | `MIT` |
| `beat-this` | `1.1.0` | `MIT` |
| `BS-RoFormer` | `1.4.1` | `MIT` |
| `certifi` | `2026.11.20` | `MPL-2.0` |
| `cffi` | `2.1.1` | `MIT-0` |
| `charset-normalizer` | `3.5.3` | `MIT` |
| `click` | `8.5.1` | `BSD-3-Clause` |
| `cloudpickle` | `3.1.3` | `BSD-3-Clause` |
| `contourpy` | `1.4.0` | `BSD-3-Clause` |
| `cycler` | `0.12.1` | `Copyright (c) 2015, matplotlib project All rights reserved.  Redistri...` |
| `decorator` | `5.3.2` | `BSD-2-Clause` |
| `demucs` | `4.1.0` | `MIT License` |
| `demucs-mlx` | `1.4.14` | `MIT License  Copyright (c) Meta Platforms, Inc. and affiliates. Copyr...` |
| `einops` | `0.8.2` | `MIT` |
| `einx` | `0.4.3` | `MIT` |
| `filelock` | `4.3.1` | `MIT` |
| `flatbuffers` | `25.12.19` | `Apache 2.0` |
| `fonttools` | `4.69.1` | `MIT` |
| `frozendict` | `2.5.1` | `LGPL-3.0-only` |
| `fsspec` | `2026.9.0` | `BSD-3-Clause` |
| `h11` | `0.16.0` | `MIT` |
| `hf-xet` | `1.8.0` | `Apache-2.0` |
| `httpcore2` | `2.16.2` | `BSD-3-Clause` |
| `httpx2` | `2.16.2` | `BSD-3-Clause` |
| `huggingface_hub` | `2.4.0` | `Apache-2.0` |
| `hydra-core` | `1.3.8` | `MIT` |
| `hyper-connections` | `0.4.11` | `MIT License  Copyright (c) 2024 Phil Wang  Permission is hereby grant...` |
| `idna` | `3.20` | `BSD-3-Clause` |
| `importlib_resources` | `7.1.0` | `Apache-2.0` |
| `Jinja2` | `3.1.6` | `License :: OSI Approved :: BSD License` |
| `joblib` | `1.6.0` | `BSD-3-Clause` |
| `jsonschema` | `4.26.0` | `MIT` |
| `jsonschema-specifications` | `2025.9.1` | `MIT` |
| `julius` | `0.2.8` | `MIT License` |
| `kiwisolver` | `1.5.1` | `=========================  The Kiwi licensing terms =================...` |
| `lameenc` | `1.9.0` | `LGPL-3.0-or-later` |
| `lazy-loader` | `0.6` | `BSD-3-Clause` |
| `librosa` | `1.0.1` | `ISC` |
| `llvmlite` | `0.50.0` | `BSD-2-Clause AND Apache-2.0 WITH LLVM-exception` |
| `MarkupSafe` | `3.0.4` | `BSD-3-Clause` |
| `matplotlib` | `3.11.2` | `License agreement for matplotlib versions 1.3.0 and later  ==========...` |
| `mido` | `1.3.3` | `MIT` |
| `mir_eval` | `0.8.2` | `MIT` |
| `mlx` | `0.31.2` | `MIT` |
| `mlx-audio-io` | `1.3.22` | `MIT` |
| `mlx-metal` | `0.31.2` | `MIT` |
| `mlx-spectro` | `0.9.7` | `MIT` |
| `mpmath` | `1.3.0` | `BSD` |
| `msgpack` | `1.2.4` | `Apache-2.0` |
| `narwhals` | `2.29.0` | `MIT` |
| `natten-mlx` | `0.3.3` | `MIT` |
| `networkx` | `3.7` | `BSD-3-Clause` |
| `numba` | `0.68.1` | `BSD` |
| `numpy` | `2.5.5` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` |
| `omegaconf` | `2.3.1` | `License :: OSI Approved :: BSD License` |
| `onnxruntime` | `1.32.0` | `MIT License` |
| `packaging` | `26.4` | `Apache-2.0 OR BSD-2-Clause` |
| `pillow` | `13.0.0` | `MIT-CMU` |
| `platformdirs` | `4.14.8` | `MIT` |
| `pooch` | `1.9.0` | `BSD-3-Clause` |
| `PoPE-pytorch` | `0.2.1` | `MIT License  Copyright (c) 2026 Phil Wang  Permission is hereby grant...` |
| `pretty_midi` | `0.2.11.post0` | `MIT` |
| `protobuf` | `7.36.2` | `3-Clause BSD License` |
| `pycparser` | `3.12` | `BSD-3-Clause` |
| `pydantic` | `2.14.4` | `MIT` |
| `pydantic_core` | `2.50.5` | `MIT` |
| `Pygments` | `2.21.0` | `BSD-2-Clause` |
| `pyloudnorm` | `0.2.0` | `MIT` |
| `pyparsing` | `3.3.3` | `MIT` |
| `python-dateutil` | `4.0.0` | `BSD-3-Clause` |
| `PyYAML` | `6.0.4` | `MIT` |
| `referencing` | `0.37.0` | `MIT` |
| `requests` | `2.34.2` | `Apache-2.0` |
| `resampy` | `0.4.2` | `ISC` |
| `rotary-embedding-torch` | `0.9.2` | `MIT` |
| `rpds-py` | `2026.9.1` | `MIT` |
| `safetensors` | `0.8.0` | `License :: OSI Approved :: Apache Software License` |
| `scikit-learn` | `1.9.1` | `BSD-3-Clause` |
| `scipy` | `1.18.1` | `Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.  All ...` |
| `setuptools` | `80.10.2` | `MIT` |
| `six` | `1.17.0` | `MIT` |
| `soundfile` | `0.14.0` | `BSD 3-Clause License` |
| `soxr` | `1.1.0` | `LGPL-2.1-or-later` |
| `sphn` | `0.2.1` | `UNKNOWN` |
| `sympy` | `1.14.0` | `BSD` |
| `threadpoolctl` | `3.8.0` | `BSD-3-Clause` |
| `torch` | `2.15.0` | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BS...` |
| `torch-einops-utils` | `0.2.10` | `MIT License  Copyright (c) 2026 Phil Wang  Permission is hereby grant...` |
| `torchaudio` | `2.11.1` | `License :: OSI Approved :: BSD License` |
| `torchfcpe` | `0.0.4` | `MIT` |
| `tqdm` | `4.70.1` | `MPL-2.0 AND MIT` |
| `truststore` | `0.10.5` | `MIT` |
| `typing-inspection` | `0.4.5` | `MIT` |
| `typing_extensions` | `4.16.0` | `PSF-2.0` |
| `tzdata` | `2026.6` | `Apache-2.0` |
| `urllib3` | `2.8.0` | `MIT` |

---

## 4. Bundled Fonts & The Truce License v1.0

### The Truce License v1.0 (`LicenseRef-TruceLicense-1.0`)
```text
The Truce License
Version 1.0

This is the license for truce. It is a permissive license (MIT or
Apache-2.0, your choice) with one narrow restriction that applies only
if you redistribute truce itself as a commercial framework, or run it
as a commercial service, for other developers. That restriction is the
"Truce Framework Rider" in Section 2.


PLAIN-LANGUAGE SUMMARY (informative; the numbered terms below control)

  If you are building audio plug-ins, plug-in suites, or an internal
  SDK with truce, this license is effectively just MIT / Apache-2.0.
  Build it, ship it, sell it - no permission, no fee, no splash screen,
  no revenue cap, no strings. Most users never need to read past this
  summary.

  The single restriction: you need written permission to take truce
  itself and offer it to other developers as a commercial framework,
  or to run truce as a commercial hosted service that provides its
  framework capabilities to other developers. Free and open-source
  frameworks are exempt. See Section 2.


1.  PERMISSIVE GRANT

  truce is dual-licensed under either of:

    * Apache License, Version 2.0 (full text in LICENSE-APACHE, also at
      <https://www.apache.org/licenses/LICENSE-2.0>)

    * MIT License (full text in LICENSE-MIT, also at
      <https://opensource.org/licenses/MIT>)

  at your option, EXCEPT as narrowed by the Truce Framework Rider in
  Section 2. For every use other than the one described in Section 2,
  the Apache-2.0 / MIT grant applies with no further conditions, fee,
  splash screen, or revenue cap. This expressly includes building,
  shipping, and selling audio plug-ins, plug-in suites, and internal
  SDKs.


2.  THE TRUCE FRAMEWORK RIDER

2.1  Scope - Covered Framework Offerings

  For the purposes of this Section, a product or service is a
  "Covered Framework Offering" if it is a Commercial Offering (Section
  2.4) and it is either a Framework Product or a Framework Service.

  A "Framework Product" is a product where both:

    (i)  it is offered, distributed, sublicensed, or otherwise provided
         to third-party developers as a means of building audio plug-ins
         (CLAP, VST3, VST2, LV2, AU v2, AU v3, AAX, or successor
         specifications) or DAW host integrations; and

    (ii) the third-party developer's use of the product results in
         audio software that the third-party developer distributes to
         end users or to further developers.

  A "Framework Service" is a service that exposes, hosts, compiles, or
  operates truce's plug-in-building or audio-processing capabilities,
  over a network or as a hosted offering, and makes those truce-derived
  capabilities available to third-party developers as a means of
  building, packaging, running, or delivering their own audio plug-ins
  or host integrations. A service is a Framework Service whether the
  third-party developer interacts with truce directly or only through
  an interface the service places in front of it.

2.2  What is not covered

  The following are NOT Covered Framework Offerings, and their
  distribution and operation are fully covered by the permissive grant
  in Section 1:

    - any audio plug-in, plug-in suite, analyzer, or validator;

    - any hardware-vendor SDK or runtime that includes truce as an
      internal implementation detail and does not expose truce as part
      of its public developer interface;

    - any personal-use scripting layer, prototyping kit, or research
      library;

    - any wrapper or helper library targeting a specific DSP technique,
      GUI backend, or external dependency, even if useful to other
      plug-in authors as a transitive dependency;

    - any service whose users are end users of audio software rather
      than developers building their own audio plug-ins or host
      integrations, even where truce performs audio processing inside
      that service.

  A Framework License (Section 2.5), granted only by written permission
  from the Licensor, is required to operate or distribute a Covered
  Framework Offering. Free, OSI-licensed, non-commercial framework
  products and services are exempt - see Section 2.3.

2.3  Exemption - free, open-source frameworks

  The permission requirement in Section 2.1 does NOT apply to a
  Framework Product or Framework Service that simultaneously satisfies
  all of the following for the entire period of its distribution or
  operation:

    (a) Its complete source code is published and made freely
        accessible under an OSI-approved open-source license.
        "OSI-approved" means a license appearing on the Open Source
        Initiative's approved-licenses list at
        <https://opensource.org/licenses> at the time of distribution.

    (b) It is offered to its third-party developer users free of
        charge. Receiving voluntary donations, patronage (e.g. GitHub
        Sponsors, Open Collective, Patreon), or research / hobbyist
        grants is permitted under this exemption provided no
        contributor receives those funds as consideration for use of
        the framework.

    (c) It is not a Commercial Offering.

  Frameworks meeting (a)-(c) are covered by the permissive grant in
  Section 1 - no separate permission required. Authors of such
  frameworks are encouraged (but not required) to notify the Licensor
  and may be listed in the project's ecosystem documentation.

  If a framework subsequently becomes a Commercial Offering, the
  exemption ceases to apply from the date the Commercial Offering
  begins; continued distribution or operation from that date requires a
  written Framework License under Section 2.5. Audio software already
  built under the prior exemption is unaffected.

2.4  Commercial Offering

  A "Commercial Offering" means any product, service, or arrangement
  that:

    (i)   requires payment, subscription, license fee, royalty, or
          other monetary consideration for access to, use of,
          modification of, or distribution of the framework or its
          functionality;

    (ii)  is dual-licensed by its publisher under commercial terms in
          parallel with the open-source license referenced in Section
          2.3(a);

    (iii) is bundled with, or used to gate access to, a paid product,
          paid support contract, paid hosting service, paid training,
          paid certification, or paid consulting offering where the
          framework itself (rather than the paying customer's own audio
          software produced with the framework) is the primary value
          being sold; or

    (iv)  is offered to the public under any other arrangement whose
          principal purpose is commercial advantage or monetary
          compensation to the framework's publisher or operator.

2.5  Framework License grants

  The Licensor is under no obligation to grant a Framework License.
  When granted, the Licensor may impose any terms (including but not
  limited to attribution, contribution-back, scope limits, financial
  terms, revocation conditions, and time limits) as a condition of the
  grant. Past grants do not bind future decisions.

  Requests should be sent to `framework-licensing@truce.audio` (or
  initiated as a private discussion on the truce-audio GitHub
  organization, with the maintainers tagged). A well-formed request
  describes:

    (a) the product or service being built, its developer audience, and
        what that audience receives from it;

    (b) the role truce plays inside it - core, one backend among
        several, internal implementation detail, or otherwise;

    (c) the distribution or commercialization model under which it
        reaches its third-party developers; and

    (d) the proposed terms of the requested Framework License,
        including any attribution, time, scope, or financial terms the
        requester is willing to accept.

  The Licensor will acknowledge any well-formed request within two to
  four weeks of receipt. Acknowledgement is not a grant. The Licensor
  reserves the right to deny a request without detailed reasoning.

  If you are unsure whether your product or service is a Covered
  Framework Offering, or whether the Section 2.3 exemption applies,
  contact the Licensor before shipping. Ambiguities in the boundary
  between the permissive grant and this Rider are to be resolved in
  favor of the permissive grant unless the use is plainly a Covered
  Framework Offering without satisfying the Section 2.3 exemption.


3.  TRADEMARKS

  The names "truce", "Truce", "truce.audio", any associated logos, and
  any successor identifiers are unregistered trademarks of the Licensor.
  This license grants no license to these trademarks; the Apache-2.0
  trademark non-grant clause (Section 6 of Apache-2.0) likewise applies
  and is preserved.

  You may factually refer to the software by its name (e.g. "built with
  truce") and you may keep the project's name in vendored or forked
  source code as required by the Apache-2.0 notice-preservation clause.
  You may not use the name to identify a forked, modified, or competing
  product, nor to suggest endorsement or sponsorship by the Licensor.


4.  CONTRIBUTIONS

  Unless you explicitly state otherwise, any contribution intentionally
  submitted for inclusion in the work by you, as defined in the
  Apache-2.0 license, is submitted under this Truce License (inbound =
  outbound): the permissive grant in Section 1 together with the Truce
  Framework Rider in Section 2, without any additional terms or
  conditions.


5.  DEFINITIONS

  "Licensor" means the truce project maintainers, acting through the
  contact channels listed in the project README. Where a Framework
  License grant is required under Section 2, the grant must be in
  writing from a maintainer with authority to bind the project.

  "Framework Product", "Framework Service", and "Covered Framework
  Offering" are defined in Section 2.1. "Commercial Offering" is
  defined in Section 2.4.

  "You" and "Your" have the meanings assigned in the Apache-2.0 license.

  Apache-2.0 terms otherwise govern interpretation where this license
  references Apache-2.0 mechanics. The SPDX identifier for this license
  is `LicenseRef-TruceLicense-1.0`.
```

### JetBrains Mono / Hack / Noto Emoji / emoji-icon-font (`OFL-1.1`)
```text
Copyright 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono)

This Font Software is licensed under the SIL Open Font License, Version 1.1.

This license is copied below, and is also available with a FAQ at: https://scripts.sil.org/OFL


-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
```

### Ubuntu Light (`Ubuntu-font-1.0`, bundled unmodified via `epaint_default_fonts`)
```text
-------------------------------
UBUNTU FONT LICENCE Version 1.0
-------------------------------

PREAMBLE
This licence allows the licensed fonts to be used, studied, modified and
redistributed freely. The fonts, including any derivative works, can be
bundled, embedded, and redistributed provided the terms of this licence
are met. The fonts and derivatives, however, cannot be released under
any other licence. The requirement for fonts to remain under this
licence does not require any document created using the fonts or their
derivatives to be published under this licence, as long as the primary
purpose of the document is not to be a vehicle for the distribution of
the fonts.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this licence and clearly marked as such. This may
include source files, build scripts and documentation.

"Original Version" refers to the collection of Font Software components
as received under this licence.

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to
a new environment.

"Copyright Holder(s)" refers to all individuals and companies who have a
copyright ownership of the Font Software.

"Substantially Changed" refers to Modified Versions which can be easily
identified as dissimilar to the Font Software by users of the Font
Software comparing the Original Version with the Modified Version.

To "Propagate" a work means to do anything with it that, without
permission, would make you directly or secondarily liable for
infringement under applicable copyright law, except executing it on a
computer or modifying a private copy. Propagation includes copying,
distribution (with or without modification and with or without charging
a redistribution fee), making available to the public, and in some
countries other activities as well.

PERMISSION & CONDITIONS
This licence does not grant any rights under trademark law and all such
rights are reserved.

Permission is hereby granted, free of charge, to any person obtaining a
copy of the Font Software, to propagate the Font Software, subject to
the below conditions:

1) Each copy of the Font Software must contain the above copyright
notice and this licence. These can be included either as stand-alone
text files, human-readable headers or in the appropriate machine-
readable metadata fields within text or binary files as long as those
fields can be easily viewed by the user.

2) The font name complies with the following:
(a) The Original Version must retain its name, unmodified.
(b) Modified Versions which are Substantially Changed must be renamed to
avoid use of the name of the Original Version or similar names entirely.
(c) Modified Versions which are not Substantially Changed must be
renamed to both (i) retain the name of the Original Version and (ii) add
additional naming elements to distinguish the Modified Version from the
Original Version. The name of such Modified Versions must be the name of
the Original Version, with "derivative X" where X represents the name of
the new work, appended to that name.

3) The name(s) of the Copyright Holder(s) and any contributor to the
Font Software shall not be used to promote, endorse or advertise any
Modified Version, except (i) as required by this licence, (ii) to
acknowledge the contribution(s) of the Copyright Holder(s) or (iii) with
their explicit written permission.

4) The Font Software, modified or unmodified, in part or in whole, must
be distributed entirely under this licence, and must not be distributed
under any other licence. The requirement for fonts to remain under this
licence does not affect any document created using the Font Software,
except any version of the Font Software extracted from a document
created using the Font Software may only be distributed under this
licence.

TERMINATION
This licence becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM OTHER
DEALINGS IN THE FONT SOFTWARE.
```

---

## 5. Rust Dependencies (`Cargo.lock`)

| Crate | Version | License | Repository |
|---|---|---|---|
| `accesskit` | `0.24.1` | `MIT OR Apache-2.0` | https://github.com/AccessKit/accesskit |
| `adler2` | `2.0.1` | `0BSD OR MIT OR Apache-2.0` | https://github.com/oyvindln/adler2 |
| `ahash` | `0.8.14` | `MIT OR Apache-2.0` | https://github.com/tkaitchuck/ahash |
| `aho-corasick` | `1.1.5` | `Unlicense OR MIT` | https://github.com/BurntSushi/aho-corasick |
| `allocator-api2` | `0.2.21` | `MIT OR Apache-2.0` | https://github.com/zakarumych/allocator-api2 |
| `alsa` | `0.10.0` | `Apache-2.0/MIT` | https://github.com/diwic/alsa-rs |
| `alsa` | `0.9.1` | `Apache-2.0/MIT` | https://github.com/diwic/alsa-rs |
| `alsa-sys` | `0.3.1` | `MIT` | https://github.com/diwic/alsa-sys |
| `android-build` | `0.1.4` | `MIT` | https://github.com/project-robius/android-build |
| `android_system_properties` | `0.1.6` | `MIT OR Apache-2.0` | https://github.com/nical/android_system_properties |
| `arc-swap` | `1.9.5` | `MIT OR Apache-2.0` | https://github.com/vorner/arc-swap |
| `arrayref` | `0.3.9` | `BSD-2-Clause` | https://github.com/droundy/arrayref |
| `arrayvec` | `0.7.8` | `MIT OR Apache-2.0` | https://github.com/bluss/arrayvec |
| `as-raw-xcb-connection` | `1.0.1` | `MIT OR Apache-2.0` | https://github.com/psychon/as-raw-xcb-connection |
| `ash` | `0.38.0+1.3.281` | `MIT OR Apache-2.0` | https://github.com/ash-rs/ash |
| `ashpd` | `0.11.1` | `MIT` | https://github.com/bilelmoussaoui/ashpd |
| `async-broadcast` | `0.7.2` | `MIT OR Apache-2.0` | https://github.com/smol-rs/async-broadcast |
| `async-channel` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-channel |
| `async-executor` | `1.14.1` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-executor |
| `async-fs` | `2.2.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-fs |
| `async-io` | `2.6.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-io |
| `async-lock` | `3.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-lock |
| `async-net` | `2.0.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-net |
| `async-process` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-process |
| `async-recursion` | `1.2.0` | `MIT OR Apache-2.0` | https://github.com/dcchut/async-recursion |
| `async-signal` | `0.2.14` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-signal |
| `async-task` | `4.7.1` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/async-task |
| `async-trait` | `0.1.92` | `MIT OR Apache-2.0` | https://github.com/dtolnay/async-trait |
| `atomic-waker` | `1.1.2` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/atomic-waker |
| `autocfg` | `1.5.1` | `Apache-2.0 OR MIT` | https://github.com/cuviper/autocfg |
| `base64` | `0.22.1` | `MIT OR Apache-2.0` | https://github.com/marshallpierce/rust-base64 |
| `baseview-truce` | `0.1.1-truce.14` | `MIT OR Apache-2.0` | https://github.com/truce-audio/baseview |
| `bit-set` | `0.8.0` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-set |
| `bit-set` | `0.9.1` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-set |
| `bit-vec` | `0.8.0` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-vec |
| `bit-vec` | `0.9.1` | `Apache-2.0 OR MIT` | https://github.com/contain-rs/bit-vec |
| `bitflags` | `1.3.2` | `MIT/Apache-2.0` | https://github.com/bitflags/bitflags |
| `bitflags` | `2.13.2` | `MIT OR Apache-2.0` | https://github.com/bitflags/bitflags |
| `block-buffer` | `0.12.1` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/utils |
| `block2` | `0.6.2` | `MIT` | https://github.com/madsmtm/objc2 |
| `blocking` | `1.7.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/blocking |
| `borrow-or-share` | `0.2.4` | `MIT-0` | https://github.com/yescallop/borrow-or-share |
| `bumpalo` | `3.20.4` | `MIT OR Apache-2.0` | https://github.com/fitzgen/bumpalo |
| `bytecount` | `0.6.9` | `Apache-2.0/MIT` | https://github.com/llogiq/bytecount |
| `bytemuck` | `1.25.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/Lokathor/bytemuck |
| `bytemuck_derive` | `1.12.1` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/Lokathor/bytemuck |
| `bytes` | `1.12.2` | `MIT` | https://github.com/tokio-rs/bytes |
| `cc` | `1.11.3` | `MIT OR Apache-2.0` | https://github.com/rust-lang/cc-rs |
| `cesu8` | `1.1.0` | `Apache-2.0/MIT` | https://github.com/emk/cesu8-rs |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` | https://github.com/rust-lang/cfg-if |
| `cfg_aliases` | `0.2.2` | `MIT` | https://github.com/katharostech/cfg_aliases |
| `chacha20` | `0.10.2` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/stream-ciphers |
| `clap-sys` | `0.5.0` | `MIT/Apache-2.0` | https://github.com/micahrj/clap-sys |
| `codespan-reporting` | `0.13.1` | `Apache-2.0` | https://github.com/brendanzab/codespan |
| `color` | `0.3.3` | `Apache-2.0 OR MIT` | https://github.com/linebender/color |
| `combine` | `4.6.9` | `MIT` | https://github.com/Marwes/combine |
| `concurrent-queue` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/concurrent-queue |
| `const-oid` | `0.10.3` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/formats |
| `core-foundation` | `0.10.1` | `MIT OR Apache-2.0` | https://github.com/servo/core-foundation-rs |
| `core-foundation-sys` | `0.8.7` | `MIT OR Apache-2.0` | https://github.com/servo/core-foundation-rs |
| `coreaudio-rs` | `0.13.0` | `MIT/Apache-2.0` | https://github.com/RustAudio/coreaudio-rs.git |
| `coremidi` | `0.9.2` | `MIT` | https://github.com/chris-zen/coremidi |
| `coremidi-sys` | `3.2.1` | `MIT` | https://github.com/jonas-k/coremidi-sys |
| `cpal` | `0.17.1` | `Apache-2.0` | https://github.com/RustAudio/cpal |
| `cpufeatures` | `0.3.1` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/utils |
| `crc32fast` | `1.5.6` | `MIT OR Apache-2.0` | https://github.com/srijs/rust-crc32fast |
| `crossbeam-deque` | `0.8.8` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-epoch` | `0.9.21` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-queue` | `0.3.14` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-utils` | `0.8.23` | `MIT OR Apache-2.0` | https://github.com/crossbeam-rs/crossbeam |
| `crunchy` | `0.2.4` | `MIT` | https://github.com/eira-fransham/crunchy |
| `crypto-common` | `0.2.2` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/traits |
| `dasp_sample` | `0.11.0` | `MIT OR Apache-2.0` | https://github.com/rustaudio/sample.git |
| `data-encoding` | `2.11.1` | `MIT` | https://github.com/ia0/data-encoding |
| `digest` | `0.11.3` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/traits |
| `dirs` | `5.0.1` | `MIT OR Apache-2.0` | https://github.com/soc/dirs-rs |
| `dirs-sys` | `0.4.1` | `MIT OR Apache-2.0` | https://github.com/dirs-dev/dirs-sys-rs |
| `dispatch2` | `0.3.1` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `displaydoc` | `0.2.7` | `MIT OR Apache-2.0` | https://github.com/yaahc/displaydoc |
| `dlib` | `0.5.3` | `MIT` | https://github.com/elinorbgr/dlib |
| `dlopen2` | `0.9.0` | `MIT` | https://github.com/OpenByteDev/dlopen2 |
| `document-features` | `0.2.12` | `MIT OR Apache-2.0` | https://github.com/slint-ui/document-features |
| `downcast-rs` | `1.2.1` | `MIT/Apache-2.0` | https://github.com/marcianx/downcast-rs |
| `ecolor` | `0.34.3` | `MIT OR Apache-2.0` | https://github.com/emilk/egui |
| `egui` | `0.34.3` | `MIT OR Apache-2.0` | https://github.com/emilk/egui |
| `egui-wgpu` | `0.34.3` | `MIT OR Apache-2.0` | https://github.com/emilk/egui/tree/main/crates/egui-wgpu |
| `either` | `1.19.0` | `MIT OR Apache-2.0` | https://github.com/rayon-rs/either |
| `email_address` | `0.2.10` | `MIT OR Apache-2.0` | https://github.com/johnstonskj/rust-email_address.git |
| `emath` | `0.34.3` | `MIT OR Apache-2.0` | https://github.com/emilk/egui/tree/main/crates/emath |
| `endi` | `1.1.1` | `MIT` | https://github.com/zeenix/endi |
| `enumflags2` | `0.7.12` | `MIT OR Apache-2.0` | https://github.com/meithecatte/enumflags2 |
| `enumflags2_derive` | `0.7.12` | `MIT OR Apache-2.0` | https://github.com/meithecatte/enumflags2 |
| `epaint` | `0.34.3` | `MIT OR Apache-2.0` | https://github.com/emilk/egui/tree/main/crates/epaint |
| `epaint_default_fonts` | `0.34.3` | `(MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0` | https://github.com/emilk/egui/tree/main/crates/epaint_default_fonts |
| `equivalent` | `1.0.3` | `Apache-2.0 OR MIT` | https://github.com/indexmap-rs/equivalent |
| `errno` | `0.3.15` | `MIT OR Apache-2.0` | https://github.com/lambda-fairy/rust-errno |
| `euclid` | `0.22.14` | `MIT OR Apache-2.0` | https://github.com/servo/euclid |
| `event-listener` | `5.4.2` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/event-listener |
| `event-listener-strategy` | `0.5.4` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/event-listener-strategy |
| `fancy-regex` | `0.20.2` | `MIT` | https://github.com/fancy-regex/fancy-regex |
| `fastrand` | `2.5.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/fastrand |
| `fdeflate` | `0.3.7` | `MIT OR Apache-2.0` | https://github.com/image-rs/fdeflate |
| `fearless_simd` | `0.3.0` | `Apache-2.0 OR MIT` | https://github.com/linebender/fearless_simd |
| `find-msvc-tools` | `0.1.15` | `MIT OR Apache-2.0` | https://github.com/rust-lang/cc-rs |
| `flate2` | `1.1.11` | `MIT OR Apache-2.0` | https://github.com/rust-lang/flate2-rs |
| `fluent-uri` | `0.4.1` | `MIT` | https://github.com/yescallop/fluent-uri-rs |
| `foldhash` | `0.1.5` | `Zlib` | https://github.com/orlp/foldhash |
| `foldhash` | `0.2.0` | `Zlib` | https://github.com/orlp/foldhash |
| `font-types` | `0.11.3` | `MIT OR Apache-2.0` | https://github.com/googlefonts/fontations |
| `font-types` | `0.12.7` | `MIT OR Apache-2.0` | https://github.com/googlefonts/fontations |
| `form_urlencoded` | `1.2.3` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url |
| `fraction` | `0.17.0` | `MIT OR Apache-2.0` | https://github.com/dnsl48/fraction.git |
| `futures-channel` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-core` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-io` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-lite` | `2.6.1` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/futures-lite |
| `futures-macro` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-task` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `futures-util` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/futures-rs |
| `gethostname` | `1.1.0` | `Apache-2.0` | https://codeberg.org/swsnr/gethostname.rs.git |
| `getrandom` | `0.2.17` | `MIT OR Apache-2.0` | https://github.com/rust-random/getrandom |
| `getrandom` | `0.3.4` | `MIT OR Apache-2.0` | https://github.com/rust-random/getrandom |
| `getrandom` | `0.4.3` | `MIT OR Apache-2.0` | https://github.com/rust-random/getrandom |
| `gl_generator` | `0.14.0` | `Apache-2.0` | https://github.com/brendanzab/gl-rs/ |
| `glob` | `0.3.4` | `MIT OR Apache-2.0` | https://github.com/rust-lang/glob |
| `glow` | `0.17.0` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/grovesNL/glow |
| `glutin_wgl_sys` | `0.6.1` | `Apache-2.0` | https://github.com/rust-windowing/glutin |
| `gpu-allocator` | `0.28.0` | `MIT OR Apache-2.0` | https://github.com/Traverse-Research/gpu-allocator |
| `gpu-descriptor` | `0.3.2` | `MIT OR Apache-2.0` | https://github.com/zakarumych/gpu-descriptor |
| `gpu-descriptor-types` | `0.2.0` | `MIT OR Apache-2.0` | https://github.com/zakarumych/gpu-descriptor |
| `half` | `2.7.1` | `MIT OR Apache-2.0` | https://github.com/VoidStarKat/half-rs |
| `hashbrown` | `0.15.5` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `hashbrown` | `0.16.1` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `hashbrown` | `0.17.2` | `MIT OR Apache-2.0` | https://github.com/rust-lang/hashbrown |
| `heck` | `0.5.0` | `MIT OR Apache-2.0` | https://github.com/withoutboats/heck |
| `hermit-abi` | `0.5.3` | `MIT OR Apache-2.0` | https://github.com/hermit-os/hermit-rs |
| `hex` | `0.4.3` | `MIT OR Apache-2.0` | https://github.com/KokaKiwi/rust-hex |
| `hexf-parse` | `0.2.1` | `CC0-1.0` | https://github.com/lifthrasiir/hexf |
| `hybrid-array` | `0.4.15` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/hybrid-array |
| `icu_collections` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_locale_core` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_normalizer` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_normalizer_data` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_properties` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_properties_data` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `icu_provider` | `2.4.0` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `idna` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url/ |
| `idna_adapter` | `1.2.2` | `Apache-2.0 OR MIT` | https://github.com/hsivonen/idna_adapter |
| `indexmap` | `2.14.2` | `Apache-2.0 OR MIT` | https://github.com/indexmap-rs/indexmap |
| `itoa` | `1.0.19` | `MIT OR Apache-2.0` | https://github.com/dtolnay/itoa |
| `java-locator` | `0.1.9` | `MIT/Apache-2.0` | https://github.com/astonbitecode/java-locator |
| `jni` | `0.21.1` | `MIT/Apache-2.0` | https://github.com/jni-rs/jni-rs |
| `jni` | `0.22.4` | `MIT OR Apache-2.0` | https://github.com/jni-rs/jni-rs |
| `jni-macros` | `0.22.4` | `MIT OR Apache-2.0` | https://github.com/jni-rs/jni-rs |
| `jni-min-helper` | `0.4.7` | `MIT OR Apache-2.0` | https://github.com/uglyoldbob/jni-min-helper |
| `jni-sys` | `0.3.1` | `MIT OR Apache-2.0` | https://github.com/jni-rs/jni-sys |
| `jni-sys` | `0.4.1` | `MIT OR Apache-2.0` | https://github.com/jni-rs/jni-sys |
| `jni-sys-macros` | `0.4.1` | `MIT OR Apache-2.0` | https://github.com/jni-rs/jni-sys |
| `jobserver` | `0.1.35` | `MIT OR Apache-2.0` | https://github.com/rust-lang/jobserver-rs |
| `js-sys` | `0.3.107` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen/tree/master/crates/js-sys |
| `jsonschema` | `0.63.1` | `MIT` | https://github.com/Stranger6667/jsonschema |
| `jsonschema-regex` | `0.63.1` | `MIT` | https://github.com/Stranger6667/jsonschema |
| `jsonschema-value` | `0.63.1` | `MIT` | https://github.com/Stranger6667/jsonschema |
| `keyboard-types` | `0.7.0` | `MIT OR Apache-2.0` | https://github.com/pyfisch/keyboard-types |
| `khronos-egl` | `6.0.0` | `MIT/Apache-2.0` | https://github.com/timothee-haudebourg/khronos-egl |
| `khronos_api` | `3.1.0` | `Apache-2.0` | https://github.com/brendanzab/gl-rs/ |
| `kurbo` | `0.13.1` | `Apache-2.0 OR MIT` | https://github.com/linebender/kurbo |
| `libc` | `0.2.191` | `MIT OR Apache-2.0` | https://github.com/rust-lang/libc |
| `libloading` | `0.8.9` | `ISC` | https://github.com/nagisa/rust_libloading/ |
| `libm` | `0.2.16` | `MIT` | https://github.com/rust-lang/compiler-builtins |
| `libredox` | `0.1.25` | `MIT` | https://gitlab.redox-os.org/redox-os/libredox.git |
| `linebender_resource_handle` | `0.1.1` | `Apache-2.0 OR MIT` | https://github.com/linebender/raw_resource_handle |
| `linux-raw-sys` | `0.12.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/sunfishcode/linux-raw-sys |
| `litemap` | `0.8.3` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `litrs` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/LukasKalbertodt/litrs |
| `lock_api` | `0.4.14` | `MIT OR Apache-2.0` | https://github.com/Amanieu/parking_lot |
| `log` | `0.4.35` | `MIT OR Apache-2.0` | https://github.com/rust-lang/log |
| `mach2` | `0.5.0` | `BSD-2-Clause OR MIT OR Apache-2.0` | https://github.com/JohnTitor/mach2 |
| `malloc_buf` | `0.0.6` | `MIT` | https://github.com/SSheldon/malloc_buf |
| `memchr` | `2.8.3` | `Unlicense OR MIT` | https://github.com/BurntSushi/memchr |
| `memoffset` | `0.6.5` | `MIT` | https://github.com/Gilnaa/memoffset |
| `memoffset` | `0.9.1` | `MIT` | https://github.com/Gilnaa/memoffset |
| `micromap` | `0.3.0` | `MIT` | https://github.com/yegor256/micromap |
| `midir` | `0.10.4` | `MIT` | https://github.com/Boddlnagg/midir |
| `midir` | `0.11.2` | `MIT` | https://github.com/Boddlnagg/midir |
| `midly` | `0.5.3` | `Unlicense` | https://github.com/negamartin/midly |
| `miniz_oxide` | `0.8.9` | `MIT OR Zlib OR Apache-2.0` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `miniz_oxide` | `0.9.1` | `MIT OR Zlib OR Apache-2.0` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `naga` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `ndk` | `0.9.0` | `MIT OR Apache-2.0` | https://github.com/rust-mobile/ndk |
| `ndk-context` | `0.1.1` | `MIT OR Apache-2.0` | https://github.com/rust-windowing/android-ndk-rs |
| `ndk-sys` | `0.6.0+11769913` | `MIT OR Apache-2.0` | https://github.com/rust-mobile/ndk |
| `nix` | `0.22.3` | `MIT` | https://github.com/nix-rust/nix |
| `nohash-hasher` | `0.2.0` | `Apache-2.0 OR MIT` | https://github.com/paritytech/nohash-hasher |
| `num` | `0.4.3` | `MIT OR Apache-2.0` | https://github.com/rust-num/num |
| `num-bigint` | `0.4.8` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-bigint |
| `num-cmp` | `0.1.0` | `MIT/Apache-2.0` | https://github.com/lifthrasiir/num-cmp |
| `num-complex` | `0.4.6` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-complex |
| `num-derive` | `0.4.2` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-derive |
| `num-integer` | `0.1.47` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-integer |
| `num-iter` | `0.1.46` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-iter |
| `num-rational` | `0.4.2` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-rational |
| `num-traits` | `0.2.19` | `MIT OR Apache-2.0` | https://github.com/rust-num/num-traits |
| `num_enum` | `0.7.6` | `BSD-3-Clause OR MIT OR Apache-2.0` | https://github.com/illicitonion/num_enum |
| `num_enum_derive` | `0.7.6` | `BSD-3-Clause OR MIT OR Apache-2.0` | https://github.com/illicitonion/num_enum |
| `objc` | `0.2.7` | `MIT` | http://github.com/SSheldon/rust-objc |
| `objc2` | `0.6.5` | `MIT` | https://github.com/madsmtm/objc2 |
| `objc2-app-kit` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-audio-toolbox` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-avf-audio` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-cloud-kit` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-audio` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-audio-types` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-data` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-foundation` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-graphics` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-image` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-location` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-text` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-core-video` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-encode` | `4.1.0` | `MIT` | https://github.com/madsmtm/objc2 |
| `objc2-foundation` | `0.3.2` | `MIT` | https://github.com/madsmtm/objc2 |
| `objc2-io-surface` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-metal` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-quartz-core` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-ui-kit` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `objc2-user-notifications` | `0.3.2` | `Zlib OR Apache-2.0 OR MIT` | https://github.com/madsmtm/objc2 |
| `once_cell` | `1.21.4` | `MIT OR Apache-2.0` | https://github.com/matklad/once_cell |
| `option-ext` | `0.2.0` | `MPL-2.0` | https://github.com/soc/option-ext.git |
| `ordered-float` | `5.5.1` | `MIT` | https://github.com/reem/rust-ordered-float |
| `ordered-stream` | `0.2.0` | `MIT OR Apache-2.0` | https://github.com/danieldg/ordered-stream |
| `outref` | `0.5.2` | `MIT` | https://github.com/Nugine/outref |
| `parking` | `2.2.1` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/parking |
| `parking_lot` | `0.12.5` | `MIT OR Apache-2.0` | https://github.com/Amanieu/parking_lot |
| `parking_lot_core` | `0.9.12` | `MIT OR Apache-2.0` | https://github.com/Amanieu/parking_lot |
| `peniko` | `0.6.1` | `Apache-2.0 OR MIT` | https://github.com/linebender/peniko |
| `percent-encoding` | `2.3.2` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url/ |
| `pico-args` | `0.5.0` | `MIT` | https://github.com/RazrFalcon/pico-args |
| `pin-project-lite` | `0.2.18` | `Apache-2.0 OR MIT` | https://github.com/taiki-e/pin-project-lite |
| `piper` | `0.2.5` | `MIT OR Apache-2.0` | https://github.com/smol-rs/piper |
| `pkg-config` | `0.3.34` | `MIT OR Apache-2.0` | https://github.com/rust-lang/pkg-config-rs |
| `png` | `0.18.1` | `MIT OR Apache-2.0` | https://github.com/image-rs/image-png |
| `polling` | `3.11.0` | `Apache-2.0 OR MIT` | https://github.com/smol-rs/polling |
| `pollster` | `0.4.0` | `Apache-2.0/MIT` | https://github.com/zesterer/pollster |
| `polycool` | `0.4.0` | `MIT OR Apache-2.0` | https://github.com/linebender/kurbo |
| `portable-atomic` | `1.15.0` | `Apache-2.0 OR MIT` | https://github.com/taiki-e/portable-atomic |
| `portable-atomic-util` | `0.2.8` | `Apache-2.0 OR MIT` | https://github.com/taiki-e/portable-atomic-util |
| `potential_utf` | `0.1.6` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `ppv-lite86` | `0.2.21` | `MIT OR Apache-2.0` | https://github.com/cryptocorrosion/cryptocorrosion |
| `presser` | `0.3.1` | `MIT OR Apache-2.0` | https://github.com/EmbarkStudios/presser |
| `proc-macro-crate` | `3.5.0` | `MIT OR Apache-2.0` | https://github.com/bkchr/proc-macro-crate |
| `proc-macro2` | `1.0.107` | `MIT OR Apache-2.0` | https://github.com/dtolnay/proc-macro2 |
| `process_path` | `0.1.4` | `MIT/Apache-2.0` | https://github.com/wesleywiser/process_path |
| `profiling` | `1.0.18` | `MIT OR Apache-2.0` | https://github.com/aclysma/profiling |
| `quick-xml` | `0.41.0` | `MIT` | https://github.com/tafia/quick-xml |
| `quote` | `1.0.47` | `MIT OR Apache-2.0` | https://github.com/dtolnay/quote |
| `r-efi` | `5.3.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | https://github.com/r-efi/r-efi |
| `r-efi` | `6.0.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` | https://github.com/r-efi/r-efi |
| `rand` | `0.10.4` | `MIT OR Apache-2.0` | https://github.com/rust-random/rand |
| `rand` | `0.9.5` | `MIT OR Apache-2.0` | https://github.com/rust-random/rand |
| `rand_chacha` | `0.10.0` | `MIT OR Apache-2.0` | https://github.com/rust-random/rand |
| `rand_chacha` | `0.9.0` | `MIT OR Apache-2.0` | https://github.com/rust-random/rand |
| `rand_core` | `0.10.1` | `MIT OR Apache-2.0` | https://github.com/rust-random/rand_core |
| `rand_core` | `0.9.5` | `MIT OR Apache-2.0` | https://github.com/rust-random/rand |
| `range-alloc` | `0.1.5` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/range-alloc |
| `raw-window-handle` | `0.5.2` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/rust-windowing/raw-window-handle |
| `raw-window-handle` | `0.6.2` | `MIT OR Apache-2.0 OR Zlib` | https://github.com/rust-windowing/raw-window-handle |
| `raw-window-metal` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/rust-windowing/raw-window-metal |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` | https://github.com/rayon-rs/rayon |
| `rayon-core` | `1.13.0` | `MIT OR Apache-2.0` | https://github.com/rayon-rs/rayon |
| `read-fonts` | `0.37.0` | `MIT OR Apache-2.0` | https://github.com/googlefonts/fontations |
| `read-fonts` | `0.40.2` | `MIT OR Apache-2.0` | https://github.com/googlefonts/fontations |
| `redox_syscall` | `0.5.18` | `MIT` | https://gitlab.redox-os.org/redox-os/syscall |
| `redox_users` | `0.4.6` | `MIT` | https://gitlab.redox-os.org/redox-os/users |
| `ref-cast` | `1.0.27` | `MIT OR Apache-2.0` | https://github.com/dtolnay/ref-cast |
| `ref-cast-impl` | `1.0.27` | `MIT OR Apache-2.0` | https://github.com/dtolnay/ref-cast |
| `referencing` | `0.63.1` | `MIT` | https://github.com/Stranger6667/jsonschema |
| `regex` | `1.13.2` | `MIT OR Apache-2.0` | https://github.com/rust-lang/regex |
| `regex-automata` | `0.4.19` | `MIT OR Apache-2.0` | https://github.com/rust-lang/regex |
| `regex-syntax` | `0.8.12` | `MIT OR Apache-2.0` | https://github.com/rust-lang/regex |
| `renderdoc-sys` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/ebkalderon/renderdoc-rs |
| `rfd` | `0.15.4` | `MIT` | https://github.com/PolyMeilex/rfd |
| `rmp` | `0.8.15` | `MIT` | https://github.com/3Hren/msgpack-rust |
| `rmp-serde` | `1.3.1` | `MIT` | https://github.com/3Hren/msgpack-rust |
| `rustc-hash` | `1.1.0` | `Apache-2.0/MIT` | https://github.com/rust-lang-nursery/rustc-hash |
| `rustc-hash` | `2.1.3` | `Apache-2.0 OR MIT` | https://github.com/rust-lang/rustc-hash |
| `rustc_version` | `0.4.1` | `MIT OR Apache-2.0` | https://github.com/djc/rustc-version-rs |
| `rustix` | `1.1.6` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/bytecodealliance/rustix |
| `rustversion` | `1.0.23` | `MIT OR Apache-2.0` | https://github.com/dtolnay/rustversion |
| `same-file` | `1.0.6` | `Unlicense/MIT` | https://github.com/BurntSushi/same-file |
| `scoped-tls` | `1.0.1` | `MIT/Apache-2.0` | https://github.com/alexcrichton/scoped-tls |
| `scopeguard` | `1.2.0` | `MIT OR Apache-2.0` | https://github.com/bluss/scopeguard |
| `self_cell` | `1.3.0` | `Apache-2.0 OR GPL-2.0-only` | https://github.com/Voultapher/self_cell |
| `semver` | `1.0.28` | `MIT OR Apache-2.0` | https://github.com/dtolnay/semver |
| `serde` | `1.0.229` | `MIT OR Apache-2.0` | https://github.com/serde-rs/serde |
| `serde_core` | `1.0.229` | `MIT OR Apache-2.0` | https://github.com/serde-rs/serde |
| `serde_derive` | `1.0.229` | `MIT OR Apache-2.0` | https://github.com/serde-rs/serde |
| `serde_json` | `1.0.154` | `MIT OR Apache-2.0` | https://github.com/serde-rs/json |
| `serde_repr` | `0.1.21` | `MIT OR Apache-2.0` | https://github.com/dtolnay/serde-repr |
| `serde_spanned` | `1.1.3` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `sha2` | `0.11.2` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/hashes |
| `shlex` | `2.0.1` | `MIT OR Apache-2.0` | https://github.com/comex/rust-shlex |
| `signal-hook-registry` | `1.4.8` | `MIT OR Apache-2.0` | https://github.com/vorner/signal-hook |
| `simd-adler32` | `0.3.10` | `MIT` | https://github.com/mcountryman/simd-adler32 |
| `simd_cesu8` | `1.2.0` | `Apache-2.0 OR MIT` | https://github.com/seancroach/simd_cesu8 |
| `simdutf8` | `0.1.5` | `MIT OR Apache-2.0` | https://github.com/rusticstuff/simdutf8 |
| `skrifa` | `0.40.0` | `MIT OR Apache-2.0` | https://github.com/googlefonts/fontations |
| `skrifa` | `0.43.2` | `MIT OR Apache-2.0` | https://github.com/googlefonts/fontations |
| `slab` | `0.4.12` | `MIT` | https://github.com/tokio-rs/slab |
| `slotmap` | `1.1.1` | `Zlib` | https://github.com/orlp/slotmap |
| `smallvec` | `1.16.6` | `MIT OR Apache-2.0` | https://github.com/smallvec/smallvec |
| `spirv` | `0.4.0+sdk-1.4.341.0` | `Apache-2.0` | https://github.com/gfx-rs/rspirv |
| `stable_deref_trait` | `1.2.1` | `MIT OR Apache-2.0` | https://github.com/storyyeller/stable_deref_trait |
| `static_assertions` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/nvzqz/static-assertions-rs |
| `strict-num` | `0.1.1` | `MIT` | https://github.com/RazrFalcon/strict-num |
| `strum` | `0.28.0` | `MIT` | https://github.com/Peternator7/strum |
| `strum_macros` | `0.28.0` | `MIT` | https://github.com/Peternator7/strum |
| `syn` | `2.0.119` | `MIT OR Apache-2.0` | https://github.com/dtolnay/syn |
| `syn` | `3.0.10` | `MIT OR Apache-2.0` | https://github.com/dtolnay/syn |
| `synstructure` | `0.14.0` | `MIT` | https://github.com/mystor/synstructure |
| `tempfile` | `3.27.0` | `MIT OR Apache-2.0` | https://github.com/Stebalien/tempfile |
| `thiserror` | `1.0.69` | `MIT OR Apache-2.0` | https://github.com/dtolnay/thiserror |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` | https://github.com/dtolnay/thiserror |
| `thiserror-impl` | `1.0.69` | `MIT OR Apache-2.0` | https://github.com/dtolnay/thiserror |
| `thiserror-impl` | `2.0.21` | `MIT OR Apache-2.0` | https://github.com/dtolnay/thiserror |
| `tiny-skia` | `0.12.0` | `BSD-3-Clause` | https://github.com/linebender/tiny-skia |
| `tiny-skia-path` | `0.12.0` | `BSD-3-Clause` | https://github.com/linebender/tiny-skia/tree/master/path |
| `tinystr` | `0.8.5` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `tokio` | `1.54.1` | `MIT` | https://github.com/tokio-rs/tokio |
| `toml` | `1.2.3+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_datetime` | `1.1.3+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_edit` | `0.25.21+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_parser` | `1.1.7+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `toml_writer` | `1.2.0+spec-1.1.0` | `MIT OR Apache-2.0` | https://github.com/toml-rs/toml |
| `tracing` | `0.1.44` | `MIT` | https://github.com/tokio-rs/tracing |
| `tracing-attributes` | `0.1.31` | `MIT` | https://github.com/tokio-rs/tracing |
| `tracing-core` | `0.1.36` | `MIT` | https://github.com/tokio-rs/tracing |
| `truce` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-build` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-core` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-cpu` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-derive` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-driver` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-egui` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-font` | `6.3.0` | `Apache-2.0` | https://github.com/truce-audio/truce |
| `truce-gui` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-gui-types` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-gui-utils` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-loader` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-params` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-plugin` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-standalone` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-test` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-utils` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `truce-vst3` | `6.3.0` | `LicenseRef-TruceLicense-1.0` | https://github.com/truce-audio/truce |
| `type-map` | `0.5.1` | `MIT/Apache-2.0` | https://github.com/kardeiz/type-map |
| `typenum` | `1.20.1` | `MIT OR Apache-2.0` | https://github.com/paholg/typenum |
| `uds_windows` | `1.2.1` | `MIT` | https://github.com/haraldh/rust_uds_windows |
| `unicode-general-category` | `1.1.0` | `Apache-2.0` | https://github.com/yeslogic/unicode-general-category |
| `unicode-ident` | `1.0.27` | `(MIT OR Apache-2.0) AND Unicode-3.0` | https://github.com/dtolnay/unicode-ident |
| `unicode-segmentation` | `1.13.3` | `MIT OR Apache-2.0` | https://github.com/unicode-rs/unicode-segmentation |
| `unicode-width` | `0.2.3` | `MIT OR Apache-2.0` | https://github.com/unicode-rs/unicode-width |
| `url` | `2.5.9` | `MIT OR Apache-2.0` | https://github.com/servo/rust-url |
| `urlencoding` | `2.1.3` | `MIT` | https://github.com/kornelski/rust_urlencoding |
| `utf8_iter` | `1.1.0` | `Apache-2.0 OR MIT` | https://github.com/hsivonen/utf8_iter |
| `utf_types` | `1.0.0` | `Apache-2.0 OR MIT` | https://github.com/hsivonen/utf_types |
| `uuid` | `1.29.3` | `Apache-2.0 OR MIT` | https://github.com/uuid-rs/uuid |
| `uuid-simd` | `0.8.0` | `MIT` | https://github.com/Nugine/simd |
| `vello_common` | `0.0.6` | `Apache-2.0 OR MIT` | https://github.com/linebender/vello |
| `vello_cpu` | `0.0.6` | `Apache-2.0 OR MIT` | https://github.com/linebender/vello |
| `version_check` | `0.9.5` | `MIT/Apache-2.0` | https://github.com/SergioBenitez/version_check |
| `vsimd` | `0.8.0` | `MIT` | https://github.com/Nugine/simd |
| `walkdir` | `2.5.1` | `Unlicense/MIT` | https://github.com/BurntSushi/walkdir |
| `wasi` | `0.11.1+wasi-snapshot-preview1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/bytecodealliance/wasi |
| `wasip2` | `1.0.4+wasi-0.2.12` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/bytecodealliance/wasi-rs |
| `wasm-bindgen` | `0.2.130` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen |
| `wasm-bindgen-futures` | `0.4.80` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen/tree/master/crates/futures |
| `wasm-bindgen-macro` | `0.2.130` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen/tree/master/crates/macro |
| `wasm-bindgen-macro-support` | `0.2.130` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen/tree/main/crates/macro-support |
| `wasm-bindgen-shared` | `0.2.130` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen/tree/master/crates/shared |
| `wayland-backend` | `0.3.17` | `MIT` | https://github.com/smithay/wayland-rs |
| `wayland-client` | `0.31.15` | `MIT` | https://github.com/smithay/wayland-rs |
| `wayland-protocols` | `0.32.13` | `MIT` | https://github.com/smithay/wayland-rs |
| `wayland-scanner` | `0.31.11` | `MIT` | https://github.com/smithay/wayland-rs |
| `wayland-sys` | `0.31.11` | `MIT` | https://github.com/smithay/wayland-rs |
| `web-sys` | `0.3.107` | `MIT OR Apache-2.0` | https://github.com/wasm-bindgen/wasm-bindgen/tree/master/crates/web-sys |
| `web-time` | `1.1.0` | `MIT OR Apache-2.0` | https://github.com/daxpedda/web-time |
| `wgpu` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-core` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-core-deps-apple` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-core-deps-emscripten` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-core-deps-windows-linux-android` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-hal` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-naga-bridge` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `wgpu-types` | `29.0.4` | `MIT OR Apache-2.0` | https://github.com/gfx-rs/wgpu |
| `winapi` | `0.3.9` | `MIT/Apache-2.0` | https://github.com/retep998/winapi-rs |
| `winapi-i686-pc-windows-gnu` | `0.4.0` | `MIT/Apache-2.0` | https://github.com/retep998/winapi-rs |
| `winapi-util` | `0.1.11` | `Unlicense OR MIT` | https://github.com/BurntSushi/winapi-util |
| `winapi-x86_64-pc-windows-gnu` | `0.4.0` | `MIT/Apache-2.0` | https://github.com/retep998/winapi-rs |
| `windows` | `0.56.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows` | `0.61.3` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows` | `0.62.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-collections` | `0.2.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-collections` | `0.3.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-core` | `0.56.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-core` | `0.61.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-core` | `0.62.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-future` | `0.2.1` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-future` | `0.3.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-implement` | `0.56.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-implement` | `0.60.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-interface` | `0.56.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-interface` | `0.59.3` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-link` | `0.1.3` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-link` | `0.2.1` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-numerics` | `0.2.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-numerics` | `0.3.1` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-result` | `0.1.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-result` | `0.3.4` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-result` | `0.4.1` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-strings` | `0.4.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-strings` | `0.5.1` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-sys` | `0.45.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-sys` | `0.48.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-sys` | `0.52.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-sys` | `0.59.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-sys` | `0.61.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-targets` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-targets` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-targets` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-threading` | `0.1.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-threading` | `0.2.1` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_gnullvm` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_gnullvm` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_gnullvm` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_msvc` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_msvc` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_msvc` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_gnu` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_gnu` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_gnu` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_gnullvm` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_msvc` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_msvc` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_msvc` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnu` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnu` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnu` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnullvm` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnullvm` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnullvm` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_msvc` | `0.42.2` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_msvc` | `0.48.5` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_msvc` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `winnow` | `1.0.5` | `MIT` | https://github.com/winnow-rs/winnow |
| `wit-bindgen` | `0.57.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` | https://github.com/bytecodealliance/wit-bindgen |
| `writeable` | `0.6.4` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `x11-dl` | `2.21.0` | `MIT` | https://github.com/AltF02/x11-rs.git |
| `x11rb` | `0.13.2` | `MIT OR Apache-2.0` | https://github.com/psychon/x11rb |
| `x11rb-protocol` | `0.13.2` | `MIT OR Apache-2.0` | https://github.com/psychon/x11rb |
| `xcursor` | `0.3.11` | `MIT` | https://github.com/esposm03/xcursor-rs |
| `xml-rs` | `0.8.29` | `MIT` | https://github.com/kornelski/xml-rs |
| `yoke` | `0.8.4` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `yoke-derive` | `0.8.4` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zbus` | `5.19.0` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zbus_macros` | `5.19.0` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zbus_names` | `4.3.5` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zcheapstr` | `1.4.0` | `MIT` | https://github.com/z-galaxy/zcheapstr/ |
| `zerocopy` | `0.8.65` | `BSD-2-Clause OR Apache-2.0 OR MIT` | https://github.com/google/zerocopy |
| `zerocopy-derive` | `0.8.65` | `BSD-2-Clause OR Apache-2.0 OR MIT` | https://github.com/google/zerocopy |
| `zerofrom` | `0.1.8` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerofrom-derive` | `0.1.8` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerotrie` | `0.2.5` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerovec` | `0.11.9` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zerovec-derive` | `0.11.7` | `Unicode-3.0` | https://github.com/unicode-org/icu4x |
| `zlib-rs` | `0.6.9` | `Zlib` | https://github.com/trifectatechfoundation/zlib-rs |
| `zmij` | `1.0.23` | `MIT` | https://github.com/dtolnay/zmij |
| `zstd` | `0.14.5` | `BSD-3-Clause` | https://github.com/gyscos/zstd-rs |
| `zstd-safe` | `8.4.0` | `BSD-3-Clause` | https://github.com/gyscos/zstd-rs |
| `zstd-sys` | `2.2.0+zstd.1.6.0` | `BSD-3-Clause AND BSD-2-Clause` | https://github.com/gyscos/zstd-rs |
| `zvariant` | `5.15.1` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zvariant_derive` | `5.15.1` | `MIT` | https://github.com/z-galaxy/zbus/ |
| `zvariant_utils` | `4.2.0` | `MIT` | https://github.com/z-galaxy/zbus/ |
