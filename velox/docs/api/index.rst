=================
API Reference
=================

This section contains generated reference documentation for Velox public APIs.

For learning-oriented content and end-to-end examples, start with:

* :doc:`Velox in 10 minutes </velox-in-10-min>`
* :doc:`Developer Guide </develop>`
* :doc:`Programming Guide </programming-guide>`
* :doc:`PyVelox bindings </bindings/python/index>`

Building locally
----------------

From the repository root:

.. code-block:: bash

    # Create a venv with the documentation dependencies (see pyproject.toml extras).
    uv sync --extra docs
    source .venv/bin/activate
    cd velox/docs
    make html

The C++ reference is generated automatically during the Sphinx build when
`doxygen` is available in `PATH`.

.. toctree::
    :maxdepth: 2

    cpp
