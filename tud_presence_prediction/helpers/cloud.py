from google.cloud import storage
import os


class Cloud:
    """
    Provides functions necessary for training on cloud
    """

    @staticmethod
    def upload_folder(source_folder, model_name, destination_folder, logger=None):
        """
        Uploads a local folder and its contents to a GCS bucket, preserving the directory structure.

        Parameters:
        - bucket_name: The name of the GCS bucket.
        - source_folder: The local path to the folder to upload.
        - destination_folder: The destination path in the GCS bucket.
        """
        storage_client = storage.Client()

        for root, _, files in os.walk(source_folder):
            for file in files:
                local_path = os.path.join(root, file)
                relative_path = os.path.relpath(
                    local_path, start=os.path.dirname(source_folder)
                )
                blob_name = os.path.join(destination_folder, model_name, relative_path)
                blob = storage.Blob.from_string(blob_name, client=storage_client)

                blob.upload_from_filename(local_path)
                if logger:
                    logger.info(f"Uploaded {local_path} to {blob_name}")

    @staticmethod
    def get_bucket_path(model_path):
        path_components = model_path.split("/")
        filtered_components = [
            comp for comp in path_components if comp and comp != "gs:"
        ]
        bucket_name = "/".join(filtered_components[:-2])
        bucket_path = f"gs://{bucket_name}/"

        return bucket_path
