using System.Text.Json;
using Microsoft.Diagnostics.Tracing;
var values = new Dictionary<string,List<double>>();
using var source = new EventPipeEventSource(args[0]);
source.Dynamic.All += item =>
{
    if (item.ProviderName != "System.Runtime" || item.EventName != "EventCounters") return;
    if (item.PayloadValue(0) is not IDictionary<string,object> outer ||
        !outer.TryGetValue("Payload", out var payload) || payload is not IDictionary<string,object> fields) return;
    var name = fields["Name"].ToString()!;
    var type = fields["CounterType"].ToString();
    var field = type == "Sum" ? "Increment" : "Mean";
    if (!fields.TryGetValue(field, out var measurement) || !double.TryParse(measurement.ToString(), out var v) || !double.IsFinite(v)) return;
    if (!values.TryGetValue(name,out var list)) values[name] = list = new();
    list.Add(v);
};
source.Process();
if (!values.ContainsKey("gc-heap-size")) throw new Exception("No CLR GC heap counters in capture.");
var result=values.ToDictionary(pair=>pair.Key,pair=>new {samples=pair.Value.Count,mean=pair.Value.Average(),min=pair.Value.Min(),max=pair.Value.Max()});
File.WriteAllText(args[1], JsonSerializer.Serialize(result,new JsonSerializerOptions {WriteIndented=true}));
Console.WriteLine($"Read {values.Count} runtime counters.");
