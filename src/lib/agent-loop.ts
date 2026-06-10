import { invoke } from "@tauri-apps/api/core"
import { readFile } from "@/commands/fs"
import { searchWiki } from "@/lib/search"
import { streamChat, type ChatMessage, type RequestOverrides } from "@/lib/llm-client"
import type { ToolCall, ToolDefinition } from "@/lib/llm-providers"
import type { LlmConfig, SearchApiConfig } from "@/stores/wiki-store"
import { anyTxtSearchSmart, hasConfiguredAnyTxt } from "@/lib/anytxt-search"
import { resolveSearchConfig, webSearch, hasConfiguredSearchProvider } from "@/lib/web-search"

export interface AgentContext {
  projectPath: string
  dataVersion: number
  llmConfig: LlmConfig
  searchApiConfig: SearchApiConfig
  onToolActivity?: (info: {
    tool: string
    args: unknown
    status: "running" | "done" | "error"
    detail?: string
  }) => void
  onAnswerToken: (token: string) => void
  onReasoningToken?: (token: string) => void
  signal?: AbortSignal
}

export interface AgentPageRef {
  title: string
  path: string
  kind: "wiki" | "external"
  source?: string
  url?: string
  snippet?: string
}

interface AgentTool {
  def: ToolDefinition
  run: (args: Record<string, unknown>) => Promise<string>
}

/** A ChatMessage that can carry tool-call metadata. */
interface AgentChatMessage {
  role: "system" | "user" | "assistant" | "tool"
  content: string
  tool_calls?: ToolCall[]
  tool_call_id?: string
  name?: string
}

const MAX_TOOL_TURNS = 5
const MAX_TOOL_RESULT_CHARS = 8000

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

function toolsForProject(ctx: AgentContext): AgentTool[] {
  const { projectPath, dataVersion, searchApiConfig, llmConfig } = ctx
  const resolvedConfig = resolveSearchConfig(searchApiConfig)
  const anyTxtAvailable = hasConfiguredAnyTxt(searchApiConfig.anyTxt)

  return [
    {
      def: {
        name: "wiki_search",
        description:
          "Search the wiki for pages matching a natural-language query. Returns page titles, paths, and short snippets. Use this to find pages you should read afterwards. Do NOT invent page paths — always search first.",
        inputSchema: {
          type: "object" as const,
          properties: {
            query: { type: "string" as const, description: "What to look for in the wiki" },
            topK: { type: "number" as const, description: "Max results (default 10)" },
          },
          required: ["query"],
        },
      },
      run: async (args: Record<string, unknown>) => {
        const query = String(args.query || "").trim()
        if (!query) return "Error: empty query"
        const topK = typeof args.topK === "number" ? Math.max(1, Math.min(20, Math.floor(args.topK))) : 10
        const results = await searchWiki(projectPath, query)
        const limited = results.slice(0, topK)
        if (limited.length === 0) return "(no pages matched)"
        return limited
          .map((r, i) => {
            const snippet = (r.snippet || "").slice(0, 400)
            return `[${i + 1}] ${r.title || "(untitled)"} — path: ${r.path}\n    ${snippet}`
          })
          .join("\n")
      },
    },
    {
      def: {
        name: "wiki_read_file",
        description:
          "Read the full markdown of a wiki page. Pass the exact path returned by wiki_search (relative file path including .md). If you need to find pages, use wiki_search first — don't guess paths.",
        inputSchema: {
          type: "object" as const,
          properties: {
            path: { type: "string" as const, description: "Project-relative path to the .md file" },
          },
          required: ["path"],
        },
      },
      run: async (args: Record<string, unknown>) => {
        const p = String(args.path || "").trim()
        if (!p) return "Error: empty path"
        try {
          const content = await readFile(p)
          if (content == null || content.length === 0) return "(file is empty or not found)"
          if (content.length > MAX_TOOL_RESULT_CHARS) {
            return content.slice(0, MAX_TOOL_RESULT_CHARS) + `\n\n... (truncated; original ${content.length} chars)`
          }
          return content
        } catch (e) {
          return `Error reading ${p}: ${e instanceof Error ? e.message : String(e)}`
        }
      },
    },
    {
      def: {
        name: "wiki_list_index",
        description:
          "Return the wiki index (a human-curated list of pages grouped by topic). Use when the user asks what the wiki contains or how it is organized.",
        inputSchema: {
          type: "object" as const,
          properties: {
            maxChars: { type: "number" as const, description: "Max chars to return (default 4000)" },
          },
        },
      },
      run: async (args: Record<string, unknown>) => {
        const maxChars = typeof args.maxChars === "number" ? Math.max(500, args.maxChars) : 4000
        try {
          const content = await readFile(`${projectPath}/wiki/index.md`)
          if (!content) return "(no wiki/index.md found)"
          if (content.length > maxChars) {
            return content.slice(0, maxChars) + `\n\n... (truncated; original ${content.length} chars)`
          }
          return content
        } catch (e) {
          return `Error reading index: ${e instanceof Error ? e.message : String(e)}`
        }
      },
    },
    {
      def: {
        name: "wiki_expand_graph",
        description:
          "Find pages connected to a given page by outgoing / incoming wikilinks. Use after wiki_search when a relevant page links to other pages that might answer the user's question.",
        inputSchema: {
          type: "object" as const,
          properties: {
            path: { type: "string" as const, description: "Path of the page whose neighbors you want" },
          },
          required: ["path"],
        },
      },
      run: async (args: Record<string, unknown>) => {
        const p = String(args.path || "").trim()
        if (!p) return "Error: empty path"
        try {
          const r = await invoke<unknown>("graph_expand_node", {
            projectPath,
            path: p,
            dataVersion,
          })
          const arr = Array.isArray(r)
            ? (r as Array<{ id?: string; title?: string; path?: string; relevance?: number }>)
            : ((r as { nodes?: Array<{ id?: string; title?: string; path?: string; relevance?: number }> })?.nodes ?? [])
          if (arr.length === 0) return "(no graph neighbors found — the graph index may not be built yet)"
          return arr
            .slice(0, 20)
            .map((n, i) => {
              const rel = typeof n.relevance === "number" ? n.relevance.toFixed(1) : "?"
              return `[${i + 1}] ${n.title || "(untitled)"} — path: ${n.path} (relevance ${rel})`
            })
            .join("\n")
        } catch {
          return "(graph expansion not available)"
        }
      },
    },
    ...(hasConfiguredSearchProvider(resolvedConfig)
      ? [
          {
            def: {
              name: "web_search",
              description:
                "Search the public web for up-to-date information. Use when wiki content is missing or the user asks about recent events / external facts.",
              inputSchema: {
                type: "object" as const,
                properties: {
                  query: { type: "string" as const, description: "What to search the web for" },
                  topK: { type: "number" as const, description: "Max results (default 5)" },
                },
                required: ["query"],
              },
            },
            run: async (args: Record<string, unknown>) => {
              const query = String(args.query || "").trim()
              if (!query) return "Error: empty query"
              const topK = typeof args.topK === "number" ? Math.max(1, Math.min(10, Math.floor(args.topK))) : 5
              try {
                const results = await webSearch(query, resolvedConfig, topK)
                if (results.length === 0) return "(no web results found)"
                return results
                  .map((r, i) => `[E${i + 1}] ${r.title}\n    Source: ${r.source}\n    URL: ${r.url}\n    ${(r.snippet || "").slice(0, 400)}`)
                  .join("\n\n")
              } catch (e) {
                return `Web search error: ${e instanceof Error ? e.message : String(e)}`
              }
            },
          },
        ]
      : []),
    ...(anyTxtAvailable
      ? [
          {
            def: {
              name: "anytxt_search",
              description:
                "Search local documents (PDFs, DOCX, TXT, etc.) on disk via the AnyTXT indexer. Useful when wiki pages don't cover content stored in raw documents.",
              inputSchema: {
                type: "object" as const,
                properties: {
                  query: { type: "string" as const, description: "What to search local files for" },
                  topK: { type: "number" as const, description: "Max results (default 5)" },
                },
                required: ["query"],
              },
            },
            run: async (args: Record<string, unknown>) => {
              const query = String(args.query || "").trim()
              if (!query) return "Error: empty query"
              const topK = typeof args.topK === "number" ? Math.max(1, Math.min(10, Math.floor(args.topK))) : 5
              try {
                const results = await anyTxtSearchSmart(query, searchApiConfig.anyTxt, llmConfig, topK, projectPath)
                if (results.length === 0) return "(no local file matches)"
                return results
                  .map((r, i) => {
                    const path = (r as unknown as { path?: string }).path ?? (r as unknown as { url?: string }).url ?? "(unknown)"
                    const title = (r as unknown as { title?: string }).title ?? path
                    const snippet = (r as unknown as { snippet?: string }).snippet ?? ""
                    return `[L${i + 1}] ${title}\n    Path: ${path}\n    ${snippet.slice(0, 400)}`
                  })
                  .join("\n\n")
              } catch (e) {
                return `AnyTXT search error: ${e instanceof Error ? e.message : String(e)}`
              }
            },
          },
        ]
      : []),
  ]
}

// ---------------------------------------------------------------------------
// Agent loop
// ---------------------------------------------------------------------------

export async function runAgentTurn(
  ctx: AgentContext,
  messages: ChatMessage[],
  systemPrompt?: string,
): Promise<{ finalContent: string; toolCallsObserved: number; pages: AgentPageRef[] }> {
  const tools = toolsForProject(ctx)
  const toolDefs = tools.map((t) => t.def)
  const toolByName = new Map(tools.map((t) => [t.def.name, t]))

  const working: AgentChatMessage[] = []
  if (systemPrompt && systemPrompt.trim().length > 0) {
    working.push({ role: "system", content: systemPrompt })
  }
  for (const m of messages) {
    working.push({
      role: m.role,
      content: typeof m.content === "string" ? m.content : "",
      tool_calls: m.tool_calls,
    })
  }

  const pageRefs: AgentPageRef[] = []
  const seenPaths = new Set<string>()
  let totalToolCalls = 0
  let finalText = ""

  for (let turn = 0; turn < MAX_TOOL_TURNS + 1; turn += 1) {
    if (ctx.signal?.aborted) break

    let toolCallsThisTurn: ToolCall[] = []
    let textThisTurn = ""
    let errorSeen: Error | undefined

    const overrides: RequestOverrides = { tools: toolDefs }

    await streamChat(
      ctx.llmConfig,
      working as unknown as ChatMessage[],
      {
        onToken: (tok) => {
          textThisTurn += tok
          if (toolCallsThisTurn.length === 0) ctx.onAnswerToken(tok)
        },
        onReasoningToken: ctx.onReasoningToken,
        onToolCalls: (calls) => {
          toolCallsThisTurn = toolCallsThisTurn.concat(calls)
        },
        onError: (err) => {
          errorSeen = err
        },
        onDone: () => {
          // handled below
        },
      },
      ctx.signal,
      overrides,
    ).catch((err) => {
      errorSeen = err instanceof Error ? err : new Error(String(err))
    })

    if (errorSeen) throw errorSeen
    if (ctx.signal?.aborted) break

    if (toolCallsThisTurn.length > 0) {
      totalToolCalls += toolCallsThisTurn.length

      working.push({
        role: "assistant",
        content: textThisTurn,
        tool_calls: toolCallsThisTurn,
      })

      for (const tc of toolCallsThisTurn) {
        const fn = tc.function.name
        const tool = toolByName.get(fn)

        let parsed: Record<string, unknown> = {}
        try {
          parsed = tc.function.arguments ? JSON.parse(tc.function.arguments) : {}
        } catch {
          parsed = {}
        }

        ctx.onToolActivity?.({ tool: fn, args: parsed, status: "running" })

        let result: string
        if (!tool) {
          result = `Error: unknown tool "${fn}". Available: ${Array.from(toolByName.keys()).join(", ")}`
        } else {
          try {
            result = await tool.run(parsed)
            ctx.onToolActivity?.({ tool: fn, args: parsed, status: "done" })
          } catch (e) {
            result = `Error: ${e instanceof Error ? e.message : String(e)}`
            ctx.onToolActivity?.({ tool: fn, args: parsed, status: "error", detail: result })
          }
        }

        // Try to extract title / path from tool result headers for the UI refs list.
        if (fn === "wiki_search" || fn === "wiki_read_file" || fn === "wiki_expand_graph") {
          const pathFromArgs = typeof parsed.path === "string" ? parsed.path : ""
          const lines = result.split("\n")
          for (const line of lines) {
            const m = line.match(/^\s*\[\d+\]\s*(.+?)\s*—\s*path:\s*(.+?)(?:\s|$)/)
            if (m) {
              const title = m[1].trim()
              const path = m[2].trim()
              if (!seenPaths.has(path)) {
                seenPaths.add(path)
                pageRefs.push({ title, path, kind: "wiki" })
              }
            }
          }
          if (fn === "wiki_read_file" && pathFromArgs && !seenPaths.has(pathFromArgs)) {
            seenPaths.add(pathFromArgs)
            pageRefs.push({ title: pathFromArgs, path: pathFromArgs, kind: "wiki" })
          }
        } else if (fn === "web_search") {
          const lines = result.split("\n")
          for (let i = 0; i < lines.length; i++) {
            const titleLine = lines[i].match(/^\s*\[E\d+\]\s*(.+)$/)
            if (titleLine && i + 2 < lines.length) {
              const title = titleLine[1].trim()
              const urlLine = lines[i + 2]?.match(/^\s*URL:\s*(.+)$/)
              const srcLine = lines[i + 1]?.match(/^\s*Source:\s*(.+)$/)
              const url = urlLine ? urlLine[1].trim() : ""
              const source = srcLine ? srcLine[1].trim() : ""
              if (url && !seenPaths.has(url)) {
                seenPaths.add(url)
                pageRefs.push({ title, path: url, kind: "external", source, url })
              }
            }
          }
        } else if (fn === "anytxt_search") {
          const lines = result.split("\n")
          for (let i = 0; i < lines.length; i++) {
            const titleLine = lines[i].match(/^\s*\[L\d+\]\s*(.+)$/)
            if (titleLine && i + 1 < lines.length) {
              const title = titleLine[1].trim()
              const pathLine = lines[i + 1]?.match(/^\s*Path:\s*(.+)$/)
              const path = pathLine ? pathLine[1].trim() : title
              if (path && !seenPaths.has(path)) {
                seenPaths.add(path)
                pageRefs.push({ title, path, kind: "wiki" })
              }
            }
          }
        }

        working.push({ role: "tool", content: String(result), tool_call_id: tc.id, name: fn })
      }

      finalText = ""
      continue
    }

    finalText = textThisTurn
    break
  }

  return { finalContent: finalText, toolCallsObserved: totalToolCalls, pages: pageRefs }
}

// ---------------------------------------------------------------------------
// Default system prompt
// ---------------------------------------------------------------------------

export function wikiAgentSystemPrompt(projectName: string): string {
  return (
    `You are an assistant answering questions about the project "${projectName}". ` +
    `You have access to the project's wiki via tools. ` +
    `When a question cannot be answered from context already in the conversation, ` +
    `call wiki_search to find relevant pages, then call wiki_read_file on the ` +
    `most promising paths. Use wiki_expand_graph when a page's links look more ` +
    `relevant than its body. Do NOT guess paths — always search first. ` +
    `Do NOT invent information. Cite page titles in your answer using " — from <page title>." ` +
    `Be concise. Answer in the same language as the user's question.`
  )
}
