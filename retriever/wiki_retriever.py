import wikipedia

def retrieve_wikipedia_sentences(query, max_sentences=3):
    try:
        # Search Wikipedia for the query
        page_title = wikipedia.search(query)[0]

        # Fetch page content
        page_content = wikipedia.page(page_title).content

        # Split into sentences
        sentences = page_content.split(". ")

        # Return top N sentences
        return sentences[:max_sentences]

    except Exception as e:
        return ["No relevant Wikipedia content found."]