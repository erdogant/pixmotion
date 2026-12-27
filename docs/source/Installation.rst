Installation Examples
#####################

Recommende is to install ``pixmotion`` from an isolated Python environment using conda or Pyenv:

Create Conda Environment
**************************

.. code-block:: console

    conda create -n env_pixmotion python=3.12
    conda activate env_pixmotion


Create Pyenv Environment
**************************

.. code-block:: console

    # Create a new project directory
    mkdir my_pixmotion_project
    cd my_pixmotion_project

    # Create virtual environment
    python -m venv venv

    # Activate it
    # On macOS/Linux:
    source venv/bin/activate

    # On Windows:
    venv\Scripts\activate

    # Install memvid
    pip install pixmotion


Pypi
**********************

.. code-block:: console

    # Install from Pypi:
    pip install pixmotion

    # Force update to latest version
    pip install -U pixmotion


Github Source
************************************

.. code-block:: console

    # Install directly from github
    pip install git+https://github.com/erdogant/pixmotion



Uninstalling
################

Remove environment
**********************

.. code-block:: console

   # List all the active environments. pixmotion should be listed.
   conda env list

   # Remove the pixmotion environment
   conda env remove --name pixmotion

   # List all the active environments. pixmotion should be absent.
   conda env list


Remove installation
**********************

Note that the removal of the environment will also remove the ``pixmotion`` installation.

.. code-block:: console

    # Install from Pypi:
    pip uninstall pixmotion
