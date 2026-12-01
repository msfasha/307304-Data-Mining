# VS Code, Python, Jupyter Notebook and GitHub Copilot

**Video walkthrough:** [Watch the VS Code installation guide video](https://1drv.ms/v/c/29f960dd4fcda274/IQDSZ7-4kQHZSZc3gp9wMcFlAcM9r9hyUoKnvTcNPN9QM0g?e=qLiGJr)

## Installation and Configuration Guide

This guide establishes a Python development environment for programming, data analysis, machine learning and AI-assisted development. Instructions primarily target Windows users.

## 1. Install Python

1. Visit [Python Downloads](https://www.python.org/downloads/).
2. Download a recent stable Python version compatible with your course libraries.
3. Run the installer and enable **Add Python to PATH** if offered.
4. Open Command Prompt or PowerShell and verify the installation:

```bash
python --version
python -m pip --version
```

## 2. Install Visual Studio Code

1. Visit [VS Code Downloads](https://code.visualstudio.com/download).
2. Download and run the installer for your operating system.
3. On Windows, enable Add to PATH, register Code as an editor, and optionally add Open with Code to the context menu.
4. Launch VS Code.

## 3. Create a GitHub account

1. Visit [GitHub Signup](https://github.com/signup).
2. Create a free account and verify your email address.
3. Sign in to GitHub.

## 4. Install VS Code extensions

Open Extensions using `Ctrl + Shift + X`. Search for the following official extensions. Some are installed automatically as dependencies.

| Extension | Publisher | Purpose |
|---|---|---|
| [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) | Microsoft | Python development |
| [Pylance](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-pylance) | Microsoft | IntelliSense and analysis |
| [Python Debugger](https://marketplace.visualstudio.com/items?itemName=ms-python.debugpy) | Microsoft | Debugging |
| [Python Environments](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-python-envs) | Microsoft | Environment management |
| [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) | Microsoft | Notebook support |
| [Jupyter Cell Tags](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.vscode-jupyter-cell-tags) | Microsoft | Cell tagging (optional) |
| [Jupyter Notebook Renderers](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter-renderers) | Microsoft | Rich notebook outputs |
| [Jupyter Slide Show](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.vscode-jupyter-slideshow) | Microsoft | Slides (optional) |
| [GitHub Copilot Chat](https://marketplace.visualstudio.com/items?itemName=GitHub.copilot-chat) | GitHub | AI assistance |

Recent VS Code versions integrate Copilot; older versions may require the separate GitHub Copilot extension.

## 5. Configure a Python environment

1. Create a folder named `PythonProjects`.
2. In VS Code, select **File > Open Folder** and open this folder.
3. Press `Ctrl + Shift + P` to open the Command Palette.
4. Select **Python: Create Environment**, then **Venv**.
5. Select your installed Python version. VS Code creates a `.venv` environment.
6. Run **Python: Select Interpreter** from the Command Palette and select the `.venv` interpreter.

## 6. Install Python libraries

Select **Terminal > New Terminal**. Confirm the terminal is using the virtual environment before running:

```bash
python -m pip install --upgrade pip
python -m pip install jupyter ipykernel
```

Recommended libraries for data analysis and machine learning:

```bash
python -m pip install numpy pandas matplotlib seaborn scipy scikit-learn openpyxl
```

| Library | Purpose |
|---|---|
| Jupyter | Notebook ecosystem |
| IPyKernel | Python notebook execution |
| NumPy | Numerical computing |
| Pandas | Data manipulation |
| Matplotlib | Visualization |
| Seaborn | Statistical visualization |
| SciPy | Scientific computing |
| Scikit-learn | Machine learning |
| OpenPyXL | Excel files |

Only `ipykernel` is required for typical local Python notebook execution in VS Code; the full Jupyter package is included for broader compatibility.

## 7. Create and test a Jupyter Notebook

1. Open the Command Palette (`Ctrl + Shift + P`).
2. Select **Create: New Jupyter Notebook**.
3. Save the notebook as `Test.ipynb`.
4. Click **Select Kernel** in the upper-right corner.
5. Select **Python Environments**, then the `.venv` environment.
6. Enter the following code and press `Shift + Enter`:

```python
print("Hello, Python!")
```

Expected output: `Hello, Python!`

Test the recommended libraries in another cell:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
import sklearn
import openpyxl

print("All libraries imported successfully!")
```

## 8. Enable GitHub Copilot

1. Visit [GitHub Copilot Settings](https://github.com/settings/copilot).
2. Sign in and activate an available Copilot plan, such as Copilot Free.
3. Return to VS Code and click the Copilot icon.
4. Select **Use AI Features** or the available sign-in option.
5. Sign in with your GitHub account and authorize VS Code in your browser.
6. Return to VS Code and verify that Copilot is active.

Copilot Free is subject to usage limits. Eligible university students and faculty can apply for [GitHub Education](https://education.github.com/) benefits. See [Copilot plans](https://github.com/features/copilot/plans) for current options.

## 9. Test GitHub Copilot

Create a notebook code cell and type:

```python
# Create a list of 100 random numbers and calculate the mean
```

Wait for a suggestion and press `Tab` to accept it. Alternatively, open Copilot Chat and enter:

> Create a Python code cell that generates 100 random numbers, calculates their mean and standard deviation, and displays a histogram.

Review generated code before executing it.

## 10. Install Git (recommended, optional)

1. Visit [Git Downloads](https://git-scm.com/downloads).
2. Install Git and restart VS Code.
3. Verify and configure Git in the terminal:

```bash
git --version
git config --global user.name "Your Name"
git config --global user.email "Your Email"
```

Git is useful for downloading course repositories and version control, but is not required for local notebooks or Copilot.

## Installation checklist

- [ ] Install Python.
- [ ] Install VS Code.
- [ ] Create and verify a GitHub account.
- [ ] Install Python and Jupyter extensions.
- [ ] Create a Python virtual environment.
- [ ] Select the Python interpreter.
- [ ] Install Jupyter and recommended libraries.
- [ ] Create a notebook and select its kernel.
- [ ] Test notebook execution.
- [ ] Enable GitHub Copilot and sign in.
- [ ] Test Copilot code generation.
- [ ] Install Git (optional).

## Official documentation

- [Python in VS Code](https://code.visualstudio.com/docs/languages/python)
- [Jupyter Notebooks in VS Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks)
- [GitHub Copilot in VS Code](https://code.visualstudio.com/docs/copilot/overview)
- [VS Code Extension Marketplace](https://marketplace.visualstudio.com/vscode)

**Note:** Separate installations of Anaconda, JupyterLab, PyCharm or GitHub Desktop are not necessary for this setup. Menu labels may vary by VS Code version.
