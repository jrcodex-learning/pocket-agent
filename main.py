from agent import client, MODEL

response = client.models.generate_content(model=MODEL, contents="In one sentence, what is an AI agent?")
print(response.text)
