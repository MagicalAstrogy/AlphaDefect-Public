using System.Diagnostics.Tracing;
using Microsoft.Diagnostics.NETCore.Client;

var provider = new EventPipeProvider("Microsoft-Windows-DotNETRuntime", EventLevel.Informational, 0x800001);
var config = new EventPipeSessionConfiguration(new[] { provider }, 1, rundownKeyword: 0, requestStackwalk: false);
foreach (string value in args)
{
    int pid = int.Parse(value);
    using var session = new DiagnosticsClient(pid).StartEventPipeSession(config);
    var read = session.EventStream.CopyToAsync(Stream.Null);
    await Task.Delay(170);
    session.Stop();
    await read.WaitAsync(TimeSpan.FromSeconds(8));
    Console.WriteLine(pid);
}
