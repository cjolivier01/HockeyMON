# HockeyMON licensing

You may redistribute and modify original HockeyMON code and documentation under
the GNU General Public License as published by the Free Software Foundation,
either version 3 or (at your option) any later version (`GPL-3.0-or-later`).
The full text is in `LICENSE`. In Bazel-built wheels, the package’s `COPYING.txt` includes
this grant, the GPL and upstream notices.

Chris Olivier also offers the contributions he owns in earlier revisions under
these terms from their first appearance. Earlier grants remain available.

Third-party code, submodules, model weights and datasets retain their own terms.
The original MIT notice for FairMOT is in `LICENSES/FairMOT-MIT.txt`.
For the LightGlue-derived extractor and the Magic Leap SuperPoint code and
weights, see `hmlib/stitching/SUPERPOINT_NOTICE.md` and the notice in
`hmlib/stitching/superpoint.py`. PARSeq and its included models carry notices
under `xmodels/str/parseq/`.

The Bazel wheels bundle Enblend (GPLv2 or later, copyright 2004–2009 Andrew
Mihal and 2009–2017 Christoph Spiel). Builds that include Multiblend also
carry David Horman’s upstream notice and its component licenses in
`Multiblend-LICENSE.txt` alongside `COPYING.txt`. The native
extension includes k-means code by Wei-keng Liao and Serban Giuroiu,
hm-cupano, jetson-utils and pybind11. Their notices are in `LICENSES/`.
