import {embedMany} from "ai"
import {MDocument} from "@mastra/rag"
import z, { file } from "zod"
import {loadPDF} from "../utils/load.js"
import { createTool } from "@mastra/core/tools"
import {GoogleGenAI} from "@google/genai"
import { LibSQLVector } from '@mastra/libsql';

const vectorStore = new LibSQLVector({
    id: "localvectors",
    url: "file:local-vectors.db",
});

export const  loadPDFTool = createTool({
    id: "loadPDF",
    description: "Loads and processes a PDF file, returning its content as a document object.",
    inputSchema: z.object({
        filePath: z.string().default("data/RAG_CAMERA.pdf").describe("The path to the PDF file to be loaded."),
    }),
    outputSchema: z.object({
        document: z.any().describe("The processed document object."),
    }),
    execute : async(input) => {
        try {
            const pdfData = await loadPDF(input.filePath);
            console.log("PDF data loaded successfully.");
            console.log("pdfData:", pdfData);
            const doc = await MDocument.fromText(pdfData);
            console.log("Document created successfully.");
            const chunks = await doc.chunk({
                strategy: "semantic-markdown",
                maxSize: 1000,
                overlap: 200,          
            });
            console.log("Document chunked successfully.");
            
            const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

            const embeddingResponse = await ai.models.embedContent({
                model: "gemini-embedding-001",
                contents: chunks.map(chunk => chunk.text),
                config: {
                    outputDimensionality: 1536,   // IMPORTANT: match OpenSearch dimension
                    taskType: "RETRIEVAL_DOCUMENT",
                },
            });

            console.log("Embeddings generated successfully.");

        

            await vectorStore.createIndex({
                indexName: "pdfdocuments",
                dimension: 1536,
            });
            const vectors: number[][] = (embeddingResponse.embeddings ?? [])
                .map(e => e.values)
                .filter((v): v is number[] => Array.isArray(v));

            if (!vectors.length) {
                throw new Error("No valid embeddings returned from Google.");
            }
            await vectorStore.upsert({
                indexName: "pdfdocuments",
                vectors,
                metadata: chunks.map(chunk => ({ text: chunk.text })),
                ids: chunks.map((_, idx) => `chunk-${idx}`),
            });

            return { document: doc };
        } catch (error) {
            console.error("Error loading PDF:", error);
            throw error;
        }
}});


