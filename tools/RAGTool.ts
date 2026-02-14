import { createTool } from "@mastra/core/tools"
import {OpenSearchVector} from "@mastra/opensearch"
import {GoogleGenAI} from "@google/genai"
import { LibSQLVector } from '@mastra/libsql';
import z from "zod";

const vectorStore = new LibSQLVector({
    id: "localvectors",
    url: "file:local-vectors.db",
});

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });


export const ragTool=createTool({
    id:"ragTool",
    description:`A tool to read the already loaded PDF documents and answer questions based on them.
    When a user asks a question, you should:
    1. Use the vector database to find relevant chunks of text from the loaded PDF documents that are most similar to the user's query.
    2. Generate a concise and informative response based on the retrieved chunks, ensuring that you cite the source of the information (e.g., 'According to the document...').  
    3. If the user asks for specific details, provide them based on the retrieved information while maintaining clarity and relevance.",
    `, 
    inputSchema: z.object({
        query: z.string().describe("The user's question or query about the loaded PDF documents."),
    }),
    outputSchema: z.object({
        answer: z.string().describe("The answer generated based on the retrieved information from the PDF documents."),
    }),
    execute: async ({ query }) => {
        try {

            const embeddingResponse = await ai.models.embedContent({
                model: "gemini-embedding-001",
                contents: [query],
                config: {
                    outputDimensionality: 1536,   // IMPORTANT: match OpenSearch dimension
                    taskType: "RETRIEVAL_DOCUMENT",
                },
            
            });
                    // Make sure we have a valid embedding
            if (!embeddingResponse.embeddings || embeddingResponse.embeddings.length === 0) {
            throw new Error("Failed to get embedding for query");
            }

            // Extract the first embedding
            const queryVector: number[] = embeddingResponse.embeddings[0].values?.map(v => typeof v === "number" ? v : 0) || [];

            // Step 2: Query LibSQLVector using queryVector
            const results = await vectorStore.query({
            indexName: "pdfdocuments",
            queryVector: queryVector,
            topK:5,
            });
             if (!results.length) {
                return { answer: "No relevant information found in the documents." };
            }

            console.log("Retrieved chunks:", results.map(r => r.metadata?.text));
            // Step 2: Combine retrieved chunks into context
            const context = results.map(r => r.metadata?.text).join("\n");

            // Step 2: Generate a response based on the retrieved chunks
            const answer = `According to the retrieved information from the loaded PDF documents, ${results.map(r => r.metadata?.text).join(" ")}`;

            return {
                answer,
            };
        } catch (error) {
            throw new Error(`Failed to retrieve or generate response: ${error}`);
        }
    },
});