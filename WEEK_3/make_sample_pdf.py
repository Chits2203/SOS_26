"""Generates a small sample PDF with real, substantive content about
transformers and RAG, purely so the retrieval pipeline has something
genuine to index and search for testing/demo purposes."""

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

styles = getSampleStyleSheet()
h1 = ParagraphStyle('H1', parent=styles['Heading1'], spaceAfter=14)
h2 = ParagraphStyle('H2', parent=styles['Heading2'], spaceAfter=10)
body = ParagraphStyle('Body', parent=styles['BodyText'], spaceAfter=12, leading=16)

sections = [
    ("Transformer Architecture Notes", h1, None),
    ("1. Self-Attention", h2, None),
    ("The transformer architecture replaces recurrence entirely with a mechanism "
     "called self-attention. For each token in a sequence, the model computes "
     "three vectors via learned linear projections: a Query, a Key, and a Value. "
     "The attention score between two tokens is the scaled dot product of one "
     "token's Query and another's Key, passed through a softmax function to "
     "produce a probability distribution over all tokens. This distribution is "
     "then used to compute a weighted sum of all Value vectors, producing a new, "
     "context-aware representation for every position in the sequence "
     "simultaneously, rather than one token at a time as in recurrent networks.", body, None),

    ("2. Multi-Head Attention", h2, None),
    ("Rather than computing a single attention distribution, the transformer "
     "computes several attention distributions in parallel, called heads. Each "
     "head can, in principle, learn to specialize in a different kind of "
     "relationship between tokens; for example, one head might track subject-verb "
     "agreement while another tracks coreference between pronouns and the nouns "
     "they refer to. The outputs of all heads are concatenated together and then "
     "passed through a final linear projection back into the model's working "
     "dimension before being passed to the next layer.", body, None),

    ("3. Positional Encoding", h2, None),
    ("Self-attention by itself has no built-in sense of word order, since every "
     "token attends to every other token symmetrically. To give the model "
     "information about position, a positional encoding vector is added to each "
     "token's embedding before it enters the first attention layer. The original "
     "transformer paper used fixed sinusoidal functions of position; many modern "
     "large language models instead use rotary position embeddings (RoPE), which "
     "encode relative rather than absolute position directly inside the attention "
     "computation itself.", body, None),

    ("4. Retrieval-Augmented Generation", h2, None),
    ("Retrieval-Augmented Generation, or RAG, addresses a core limitation of large "
     "language models: their knowledge is frozen at training time and cannot be "
     "updated without retraining. RAG instead retrieves relevant passages from an "
     "external document collection at the moment a question is asked, and inserts "
     "those passages directly into the model's prompt before it generates an "
     "answer. This allows the model to answer questions about private documents, "
     "recent events, or any text it was never trained on, while also making its "
     "answers more verifiable, since the retrieved source passages can be shown "
     "to the user alongside the generated answer.", body, None),

    ("5. Embeddings and Cosine Similarity", h2, None),
    ("To retrieve relevant passages, both the user's query and every chunk of the "
     "document collection are converted into embeddings: dense numerical vectors "
     "produced by a model trained so that semantically similar text produces "
     "nearby vectors in the embedding space. The most common way to measure how "
     "similar two embeddings are is cosine similarity, which measures the angle "
     "between two vectors while ignoring their magnitude. A cosine similarity "
     "close to one indicates the two pieces of text are about the same topic, "
     "while a value close to zero indicates they are unrelated.", body, None),

    ("6. Vector Databases", h2, None),
    ("Comparing a query embedding against every single document chunk by brute "
     "force becomes slow once a collection contains many thousands of chunks. "
     "Vector databases such as ChromaDB and FAISS solve this by indexing "
     "embeddings using approximate nearest neighbour algorithms, which trade a "
     "small amount of retrieval accuracy for very large gains in query speed. "
     "ChromaDB additionally provides built-in persistence to disk and a simple "
     "interface for storing both the embedding and the original source text "
     "together, which makes it convenient for small to medium sized retrieval "
     "projects.", body, None),
]

doc = SimpleDocTemplate(
    "/home/claude/rag_pipeline/sample_pdfs/transformer_rag_notes.pdf",
    pagesize=letter,
    topMargin=1 * inch, bottomMargin=1 * inch,
    leftMargin=1 * inch, rightMargin=1 * inch,
)

flow = []
for text, style, _ in sections:
    flow.append(Paragraph(text, style))
    flow.append(Spacer(1, 6))

doc.build(flow)
print("PDF created.")
