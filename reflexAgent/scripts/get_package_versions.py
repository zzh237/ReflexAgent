# get_package_versions.py
import sys
import os
import importlib

def get_package_version(package_name):
    """
    Tries to import a package and return its __version__ attribute.
    Returns 'Not Found' if the package cannot be imported or has no __version__ attribute.
    Returns 'N/A (no __version__ attribute)' if imported but version attribute is missing.
    """
    try:
        module = importlib.import_module(package_name)
        version = getattr(module, '__version__', 'N/A (no __version__ attribute)')
        return version
    except ImportError:
        return "Not Found"
    except Exception as e:
        return f"Error importing {package_name}: {str(e)}"

def main():
    # Determine the output file path.
    # This will save "package_versions.txt" in the directory where the script is executed.
    # You can then move this file to your desired project folder.
    output_filename = "package_versions2.txt"
    try:
        # Get current working directory from where the script is called
        current_working_directory = os.getcwd()
        output_file_path = os.path.join(current_working_directory, output_filename)
    except Exception as e:
        print(f"Error determining output path using os.getcwd(): {e}")
        print("Defaulting to saving in the script's directory (if possible).")
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            output_file_path = os.path.join(script_dir, output_filename)
        except NameError: # __file__ is not defined in some interactive environments like a plain Python interpreter
            print("Error: Cannot determine script directory. Saving to a fixed path 'package_versions.txt'.")
            output_file_path = output_filename


    print(f"Detecting package versions...")

    versions = {
        "Python": sys.version.split()[0], # Get just the Python version number string
        "torch": get_package_version("torch"),
        "vllm": get_package_version("vllm"),
        "transformers": get_package_version("transformers"),
        "datasets": get_package_version("datasets"),
        "peft": get_package_version("peft"),
        "accelerate": get_package_version("accelerate"),
        "bitsandbytes": get_package_version("bitsandbytes"),
        "trl": get_package_version("trl"), # Will show "Not Found" if not yet installed
        "pandas": get_package_version("pandas"),
        "numpy": get_package_version("numpy"),
        "sentencepiece": get_package_version("sentencepiece"),
        "protobuf": get_package_version("protobuf"),
        "mem0ai": get_package_version("mem0ai") # From your requirements list
        # Add any other packages you are interested in here
    }

    print("\n--- Detected Versions ---")
    for package, version in versions.items():
        print(f"{package}: {version}")

    try:
        with open(output_file_path, "w", encoding="utf-8") as f: # Use utf-8 encoding for the output file
            f.write("--- Detected Package Versions ---\n")
            for package, version in versions.items():
                f.write(f"{package}: {version}\n")
        print(f"\nVersion information saved to: {output_file_path}")
        print("You can copy this file to your main project folder if needed.")
    except IOError as e:
        print(f"\nError: Could not write to file {output_file_path}. IO Error: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred while writing to file: {e}")

if __name__ == "__main__":
    main()