import nltk

# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('maxent_ne_chunker', quiet=True)
nltk.download('words', quiet=True)

class NerEnhancer:
    """
    NER Enhancer: Extracts named entities using NLTK and prepares features.
    """
    def extract_entities(self, text: str):
        """
        Process a single text and return list of (entity, label)
        """
        from nltk import word_tokenize, pos_tag, ne_chunk
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        tree = ne_chunk(pos_tags, binary=False)

        entities = []
        for subtree in tree:
            if hasattr(subtree, "label"):
                entity = " ".join([token for token, pos in subtree.leaves()])
                entities.append((entity, subtree.label()))
        return entities
