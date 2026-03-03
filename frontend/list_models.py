from google import genai

client = genai.Client(api_key="AIzaSyB20KgRpwQOF6LRcp1sxxK0sdB_J64e1wo")

print("Available models:")
for m in client.models.list():
    print(m.name)