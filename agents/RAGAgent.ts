import { Agent } from "@mastra/core/agent";
import { GoogleGenAI } from "@google/genai"
import { LibSQLStore, LibSQLVector } from '@mastra/libsql';
import { ragTool } from "../tools/RAGTool.js";
import { SemanticRecall } from "@mastra/core/processors";
import {Memory} from "@mastra/memory";

const vectorStore = new LibSQLVector({
    id: "localvectors",
    url: "file:local-vectors.db",
});

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });


export const RAGAgent = new Agent({
    id: "RAGAgent",
    name: "RAG Agent",
    description: "An agent that can load PDF documents, generate embeddings, and store them in a vector database for retrieval.",
    model: 'groq/llama-3.3-70b-versatile',
    instructions: `You are a RAG (Retrieval-Augmented Generation) agent designed to assist with already loaded PDF documents. Your main function is to help users retrieve information from these documents based on their queries.
        When a user asks a question, you should:
        1. Use the vector database to find relevant chunks of text from the loaded PDF documents that are most similar to the user's query.
        2. Generate a concise and informative response based on the retrieved chunks, ensuring that you cite the source of the information (e.g., "According to the document...").
        3. If the user asks for specific details, provide them based on the retrieved information while maintaining clarity and relevance.
    `,
    tools: {
        ragTool
    },
    memory: new Memory({
        vector: vectorStore,
        storage: new LibSQLStore({
            id: "rag-memory-store",
            url: "file:rag-memory.db",
        }),
        embedder: ai.models.embedContent.bind(ai.models),
        options:{
            generateTitle:true,
            semanticRecall:{
                topK:3,
                messageRange:2,
                scope: "resource",
            }
        }

    }),
});