Installation
============

``DarkFlare`` needs Python 3.10 or later. From a clone of the repository:

.. code-block:: bash

   pip install -e .

This installs the core dependencies: numpy, scipy, astropy and speclite. The
Sirko & Goodman (2003) disk tables used by the models are shipped with the
package, so no disk solver is needed at run time.

Optional extras:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Extra
     - Adds
   * - ``[jax]``
     - JAX, for jitted and differentiable likelihoods (``model.compile(..., backend="jax")``).
   * - ``[disk]``
     - pagn and h5py, to rebuild the Sirko & Goodman disk tables
       (``python -m darkflare.disk.build_tables``) and to solve the original
       ``jrr25`` disk with ``legacy=True`` (without pagn the shipped table is used).
   * - ``[examples]``
     - matplotlib and emcee, for the examples and the inference tutorial.
   * - ``[docs]``
     - Sphinx, furo, matplotlib, emcee and JAX, to build this documentation.
   * - ``[test]``
     - pytest.

For example:

.. code-block:: bash

   pip install -e ".[jax,examples]"

Build the documentation locally with:

.. code-block:: bash

   pip install -e ".[docs]"
   sphinx-build -b html docs docs/_build/html

Run the tests with ``python -m pytest`` (add ``-m "not slow"`` to skip the
tests that need pagn or take more than a few seconds).
