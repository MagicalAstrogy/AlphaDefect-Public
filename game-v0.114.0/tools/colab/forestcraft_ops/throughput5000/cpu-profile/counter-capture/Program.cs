using System.Diagnostics.Tracing;
using Microsoft.Diagnostics.NETCore.Client;
var client = new DiagnosticsClient(int.Parse(args[0]));
var provider = new EventPipeProvider("System.Runtime", EventLevel.Informational, 0,
    new Dictionary<string,string> { ["EventCounterIntervalSec"] = "2" });
using var session = client.StartEventPipeSession(new[] { provider }, requestRundown: false, circularBufferMB: 4);
using var output = File.Create(args[1]);
var writing = session.EventStream.CopyToAsync(output);
await Task.Delay(TimeSpan.FromSeconds(18));
session.Stop();
await writing.WaitAsync(TimeSpan.FromSeconds(10));
