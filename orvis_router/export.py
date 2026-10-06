import os
import zipfile
import json

def export_model(output_zip: str = "orvis_model_bundle.zip"):
    """
    Bundles the trained model artifacts and configuration into a single zip file
    so it can be easily imported into the main Orvis application.
    """
    required_files = [
        "config.json",
        "models/orvis_router.npz",
        "models/vocab.json",
        "models/labels.json",
        "models/meta.json"
    ]

    # Verify all files exist before zipping
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        print(f"Error: Missing files. Have you run 'python train.py' yet?")
        print(f"Missing: {missing}")
        return

    print(f"Exporting model to {output_zip}...")
    
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for filepath in required_files:
            # We store them in the zip file under an 'orvis_router' parent directory
            # so when you extract it, it stays organized.
            arcname = os.path.join("orvis_router", filepath)
            zf.write(filepath, arcname)
            size_kb = os.path.getsize(filepath) / 1024
            print(f"  Added {filepath} ({size_kb:.1f} KB)")

    total_size_mb = os.path.getsize(output_zip) / (1024 * 1024)
    print(f"\nSuccess! Model exported to {output_zip} ({total_size_mb:.2f} MB)")
    print("You can now move this zip file to your Orvis desktop app and extract it.")

if __name__ == "__main__":
    export_model()
