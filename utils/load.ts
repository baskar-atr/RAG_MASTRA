import * as fs from "fs"
import { PDFParse } from "pdf-parse";


export async function loadPDF(filePath: string): Promise<string> {
    try {
        const buffer = fs.readFileSync(filePath)
        const uint8Array = new Uint8Array(buffer);

        const parser = new PDFParse(uint8Array);


        const data = parser.getText();
        return (await data).text.trim();
    } catch (error) {
        console.error(`Error reading file at ${filePath}:`, error)
        throw error
    }   
}