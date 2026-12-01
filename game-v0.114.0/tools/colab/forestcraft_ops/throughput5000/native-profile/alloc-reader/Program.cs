using System.Text.Json;
using Microsoft.Diagnostics.Tracing.Etlx;
using Microsoft.Diagnostics.Tracing.Parsers.Clr;

var input = Path.GetFullPath(args[0]);
var etlx = TraceLog.CreateFromEventPipeDataFile(input);
using var trace = new TraceLog(etlx);
var bytesByType = new Dictionary<string, long>();
var bytesByFrame = new Dictionary<string, long>();
var bytesByChain = new Dictionary<string, long>();
var phases = new Dictionary<string, long>();
long total = 0;
int count = 0, missing = 0;
foreach (var tick in trace.Events.ByEventType<GCAllocationTickTraceData>())
{
    long weight = tick.AllocationAmount64;
    string type = tick.TypeName ?? "unknown";
    var names = new List<string>();
    for (var frame = tick.CallStack(); frame != null; frame = frame.Caller)
        names.Add(frame.CodeAddress.FullMethodName);
    string phase = names.Any(n => n.Contains("Observation.EncodeBody")) ? "encode"
        : names.Any(n => n.Contains("RunSession.Choose")) ? "step"
        : names.Any(n => n.Contains("GetDecision")) ? "decision" : "other";
    Add(phases, phase, weight);
    Add(bytesByType, type, weight);
    foreach (var name in names.Distinct()) Add(bytesByFrame, name, weight);
    string chain = string.Join(" <- ", names.Take(8));
    Add(bytesByChain, type + " | " + chain, weight);
    if (names.Count == 0) missing++;
    total += weight;
    count++;
}
var report = new { count, missing, total, phases, types = Top(bytesByType, 40), frames = Top(bytesByFrame, 110), stacks = Top(bytesByChain, 110) };
File.WriteAllText(args[1], JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
Console.WriteLine($"Recorded {count} allocation samples, weighted {total} bytes and {missing} missing stacks.");
if (count == 0) return 2;
return 0;
static void Add(Dictionary<string,long> values, string name, long weight) => values[name] = values.GetValueOrDefault(name) + weight;
static Dictionary<string,long> Top(Dictionary<string,long> values, int count) =>
    values.OrderByDescending(pair => pair.Value).Take(count).ToDictionary(pair => pair.Key, pair => pair.Value);
