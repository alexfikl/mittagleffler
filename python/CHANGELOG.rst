Version 0.4.2 (December 30, 2026)
---------------------------------

Dependencies
^^^^^^^^^^^^

* Revert back to ``smallvec`` version 1. The newer version requires a very new
  Rust compiler, while we want to support some older ones too (e.g. this doesn't
  work on Ubuntu 26.04 LTS).

Features
^^^^^^^^

* Improve accuracy for small ``|z|`` in ``mittag_leffler(1, 2)``.

Fixes
^^^^^

* Fix incorrect factor for ``z.mittag_leffler(3, 1)``.
* Fix zero-handling in ``mittag_leffler_special``. This would have given incorrect
  NaN values or just inaccurate results.
* Fix ``alpha = inf`` cases, which result in infinite loops in the Garrappa
  algorithm.
* Fix ``alpha = 0`` special case check. It now returns inf for z = 0.

Version 0.4.1 (December 29, 2026)
---------------------------------

Maintenance
^^^^^^^^^^^

* Fix wheel build on CI using Python 3.10.

Version 0.4.0 (December 29, 2026)
---------------------------------

Dependencies
^^^^^^^^^^^^

* Bump minimum Python version to 3.12.
* Port to ``smallvec`` 2.0. This should be faster, but probably not noticeable.


Version 0.3.0 (October 20, 2026)
--------------------------------

Dependencies
^^^^^^^^^^^^

* Advertise support for Python 3.15.
* Update to the new ``pyo3`` and ``rust-numpy`` 0.30 releases.

Features
^^^^^^^^

* Implement parallel evaluation in Python using ``rayon``. This is quite a big
  performance boost. Use ``RAYON_NUM_THREADS`` to control the number of threads.

Maintenance
^^^^^^^^^^^

* Small updates to build, CI, linting.
* Update benchmark script.

Version 0.2.1 (July 13, 2026)
-----------------------------

Features
^^^^^^^^

* More performance improvements. Minor compared to last time, but still notable.
  We now use ``smallvec`` to avoid allocations and take advantage of some
  symmetries in the equations.

Maintenance
^^^^^^^^^^^

* Small updates to build and CI (dependency groups and cleanup).
* Update benchmark script.

Version 0.2.0 (March 19, 2026)
------------------------------

Features
^^^^^^^^

* The performance of the library was improve quite a bit. In the little benchmark
  on ``readthedocs.org``, its now up to 5-12x faster than the Python code and up
  to 3-7x faster than the MATLAB code.

Maintenance
^^^^^^^^^^^

* Small updates to build and CI (dependency groups and cleanup).

Version 0.1.9 (February 19, 2026)
---------------------------------

Dependencies
^^^^^^^^^^^^

* Update to the new ``pyo3`` and ``rust-numpy`` 0.28 releases.

Maintenance
^^^^^^^^^^^

* Switch to `ty <https://github.com/astral-sh/ty>`__ for type checking.
* Small updates to build and CI (dependency groups and cleanup).

Version 0.1.8 (December 12th, 2025)
-----------------------------------

Dependencies
^^^^^^^^^^^^

* Updated the Rust edition to **2024**.
* Advertise support for Python 3.14.

Maintenance
^^^^^^^^^^^

* Update linting and formatting (for new ``ruff`` and ``mypy`` mainly).

Version 0.1.7 (November 21st, 2025)
-----------------------------------

Maintenance
^^^^^^^^^^^

* Add ``long_description`` to Python bindings, so that it shows up on PyPI.

Version 0.1.6 (November 21st, 2025)
-----------------------------------

Dependencies
^^^^^^^^^^^^

* Update to the new ``pyo3`` and ``rust-numpy`` 0.27 releases.

Version 0.1.5 (October 5th, 2025)
---------------------------------

Dependencies
^^^^^^^^^^^^

* Update to the new ``pyo3`` and ``rust-numpy`` 0.26 releases.

Version 0.1.4 (June 17th, 2025)
-------------------------------

Dependencies
^^^^^^^^^^^^

* Update to the new ``pyo3`` and ``rust-numpy`` 0.25 releases.

Maintenance
^^^^^^^^^^^

* Update linting and formatting (for new ``ruff`` and ``mypy`` mainly).
* Fix seed in tests to remove flakiness.
* Fix some small typos in README.

Version 0.1.3 (February 1st, 2025)
----------------------------------

Dependencies
^^^^^^^^^^^^

* Update to the new ``rand`` 0.9.0 release.

Maintenance
^^^^^^^^^^^

* Switch to using `just <https://just.systems/>`__ for development and on the CI.
* Add a nice image to the README.
* Update linting and formatting.

Version 0.1.2 (January 4th, 2025)
---------------------------------

Maintenance
^^^^^^^^^^^

* Switch ``README.rst`` to ``README.md`` for ``crates.io``.

Version 0.1.1 (January 4th, 2025)
---------------------------------

Maintenance
^^^^^^^^^^^

* Fix CI to produce wheels for x86_64 macOS.

Version 0.1.0 (January 4th, 2025)
---------------------------------

This is the initial release of the Python bindings for the ``mittagleffler``
Rust crate. It mainly provides a simple function to evaluate the Mittag-Leffler
function as:

.. code:: python

    from pymittagleffler import mittag_leffler

    z = np.linspace(0.0, 1.0) + 1j * np.linspace(0.0, 1.0)
    ml = mittag_leffler(z, alpha=1.0, beta=2.0)

The function accepts real and complex inputs, both scalars and :mod:`numpy` arrays
of any shape. The function is applied component wise, i.e. this is different than
the existing "Matrix" Mittag-Leffler function.
