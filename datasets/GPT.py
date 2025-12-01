import base64
import os
from io import BytesIO

import cv2
from PIL import Image
import cv2
from azure.identity import AzureCliCredential, get_bearer_token_provider
from openai import AzureOpenAI, OpenAI
from azure.identity import (AzureCliCredential, ChainedTokenCredential,
                            ManagedIdentityCredential,
                            get_bearer_token_provider)
# Required packages
from openai import AzureOpenAI


# import requests
# from azure.identity import AzureCliCredential, get_bearer_token_provider

# # Get access token
# scope = "api://trapi/.default"
# credential = get_bearer_token_provider(AzureCliCredential(), scope)
# token = credential()

# # Set up request
# url = "https://trapi.research.microsoft.com/tmds/deployments"
# headers = {
#     "Authorization": f"Bearer {token}"
# }

# # Make request
# response = requests.get(url, headers=headers)
# for line in response.iter_lines():
#     print(line.decode('utf-8'))

class GPT:
    def __init__(self, scope="api://trapi/.default", api_version='2024-12-01-preview', deployment_name='GPT-4o_2024-11-20', instance='gcr/preview'):
        # Authenticate by trying az login first, then a managed identity, if one exists on the system
        self.credential = get_bearer_token_provider(ChainedTokenCredential(
            AzureCliCredential(),
            ManagedIdentityCredential(),
        ), scope)

        self.api_version = api_version
        self.deployment_name = deployment_name
        self.instance = instance
        self.endpoint = f'https://trapi.research.microsoft.com/{self.instance}'

        # Create an AzureOpenAI Client
        self.client = AzureOpenAI(
            azure_endpoint=self.endpoint,
            azure_ad_token_provider=self.credential,
            api_version=self.api_version,
        )

    def get_response(self, messages):
        # Do a chat completion and capture the response
        response = self.client.chat.completions.create(
            model=self.deployment_name,
            messages=messages,
        )
        return response.choices[0].message.content

if __name__ == "__main__":
    api_version = '2024-12-01-preview'  # Ensure this is a valid API version see: https://learn.microsoft.com/en-us/azure/ai-services/openai/api-version-deprecation#latest-ga-api-release
    #deployment_name = 'GPT-4o_2024-11-20'  # Ensure this is a valid deployment name see https://aka.ms/trapi/models for the deployment name
    #instance = 'gcr/preview' # See https://aka.ms/trapi/models for the instance name

    instance = 'gcr/shared' 
    deployment_name = 'gpt-5_2025-08-07'
    endpoint = f'https://trapi.research.microsoft.com/{instance}'
    gpt = GPT(instance=instance, deployment_name=deployment_name, api_version=api_version)

    with open('./wcep/val/cluster_0010/article_0000.txt', 'r') as f:
        context = f.read()
    prompt = f"Summarize this within 10 words: {context}"
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                # *[
                #     {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame}"}}
                #     for frame in frames[:5]  # 예: 최대 5장만 사용 (토큰 한계 고려)
                # ]
            ]
        }
    ]

    response_content = gpt.get_response(messages)
    print(response_content)